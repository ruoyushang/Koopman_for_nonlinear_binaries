"""
Causal Forecast Evaluation Script

Evaluates the Koopman/EDMD forecasting pipeline across multiple prediction horizons
and evaluation points, producing:
- ROC curves with AUC for indicator function
- MSE vs prediction horizon (model vs null)
- Per-step MSE breakdown
- Diebold-Mariano test statistics

Usage:
    python evaluate_causal_forecast.py
"""

# Thread limiting for multiprocessing - must be set BEFORE numpy/torch imports
# Set _N_WORKERS here; it will be used in the HYPERPARAMETERS section below
import os
_N_WORKERS = 8  # Number of parallel workers (set to 1 to disable multiprocessing)
if _N_WORKERS > 1:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # macOS Accelerate
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from multiprocessing import Pool
from scipy import stats
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import pickle
import time
import os
import warnings
warnings.filterwarnings('ignore')

from koopman_tools.data_utils import (
    read_time_series_data, rebin_timeseries,
    transition_indicator_function, future_flux_function
)
from koopman_tools.dict_utils import FourierDictionary
from koopman_tools.gp_utils import fit_sliding_window_gpr, compute_mean_prediction, detect_outliers
from koopman_tools.edmd_utils import edmd_wls
from koopman_tools.matrix_utils import build_hankel_matrix
from koopman_tools.torch_utils import TimeSeriesNet, create_torch_dataset, create_single_torch_dataset

# =============================================================================
# HYPERPARAMETERS
# =============================================================================

# Prediction horizons (in timesteps, bin_size=2 days)
HORIZONS = [4, 7, 11, 14]  # ~1, 2, 3, 4 weeks
HORIZON_LABELS = ['1 week', '2 weeks', '3 weeks', '4 weeks']

# Evaluation
N_EVAL_POINTS = 50
EVAL_START_FRACTION = 0.33  # Start at 1/3 through dataset

# Parallelization (set _N_WORKERS at top of file to change)
N_WORKERS = _N_WORKERS

# GP/EDMD parameters (from notebook)
BIN_SIZE = 2
WINDOW_SIZE = 5
LAG_TIME = 3
FLUX_THRESHOLD = 0
N_GP_SAMPLES = 5
STEP_SIZE = 20
OVERLAP_FACTOR = 5
LENGTH_SCALE = 50
L_FACTOR = 0.3
SIGMA_THRESHOLD = 4
N_FREQUENCIES = 3
N_EPOCHS = 50000
LR = 1e-4

# Data file
DATA_FILE = "./validation_data/4u1705_combined.txt"

# Output directory
OUTPUT_DIR = "./results"

# =============================================================================
# GLOBAL DATA (shared across workers to avoid pickling overhead)
# =============================================================================
_SHARED_DATA = {}

def _init_worker(t_raw, y_raw, dy_raw):
    """Initialize worker with shared data (called once per worker)."""
    import torch
    torch.set_num_threads(1)  # Limit PyTorch threading in workers
    _SHARED_DATA['t_raw'] = t_raw
    _SHARED_DATA['y_raw'] = y_raw
    _SHARED_DATA['dy_raw'] = dy_raw

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def train_nn_with_history(model, X, Y, n_epochs, lr, is_multioutput=False):
    """
    Train NN and return loss history (sampled every 500 epochs for efficiency).

    Args:
        model: PyTorch model
        X: Input tensor
        Y: Target tensor
        n_epochs: Number of training epochs
        lr: Learning rate
        is_multioutput: If True, don't squeeze output (for flux model)

    Returns:
        loss_history: List of loss values sampled during training
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        y_pred = model(X)
        if is_multioutput:
            loss = criterion(y_pred, Y)
        else:
            loss = criterion(y_pred.squeeze(), Y)
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:  # Sample every 500 epochs
            loss_history.append(loss.item())

    return loss_history


def diebold_mariano_test(e1, e2, h=1):
    """
    Diebold-Mariano test for comparing forecast accuracy.

    Tests if forecast errors e1 are significantly different from e2.
    Negative DM stat means model 1 (e1) is better.

    Args:
        e1: errors from model 1 (our model)
        e2: errors from model 2 (null model)
        h: forecast horizon (for HAC standard errors)

    Returns:
        dm_stat: DM test statistic
        p_value: two-sided p-value
    """
    d = e1**2 - e2**2  # loss differential

    T = len(d)
    if T < 2:
        return np.nan, np.nan

    d_mean = np.mean(d)

    # HAC variance estimator (Newey-West)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0

    for k in range(1, min(h, T-1)):
        if T - k > 1:
            gamma_k = np.cov(d[:-k], d[k:], ddof=1)[0, 1]
            gamma_sum += 2 * (1 - k/h) * gamma_k

    var_d = (gamma_0 + gamma_sum) / T

    if var_d <= 0:
        return np.nan, np.nan

    dm_stat = d_mean / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

    return dm_stat, p_value


# =============================================================================
# CORE EVALUATION FUNCTION
# =============================================================================

def evaluate_single_point(args):
    """
    Evaluate model at a single (horizon, eval_point) combination.

    Pipeline: Filter causal data -> GP smooth -> outlier removal -> refit GP
              -> Hankel matrices -> EDMD_WLS -> train NNs -> predict

    Args:
        args: Tuple of (horizon, eval_mjd, horizon_idx, eval_idx)
              Data arrays accessed via _SHARED_DATA global (avoids pickling)

    Returns:
        dict with predictions, true values, and diagnostics
    """
    horizon, eval_mjd, horizon_idx, eval_idx = args

    # Get data from shared global (set by _init_worker)
    t_raw = _SHARED_DATA['t_raw']
    y_raw = _SHARED_DATA['y_raw']
    dy_raw = _SHARED_DATA['dy_raw']

    start_time = time.time()

    try:
        # ---------------------------------------------------------------------
        # 1. Filter to causal data (before present) + future buffer for evaluation
        # ---------------------------------------------------------------------
        future_buffer = horizon * BIN_SIZE * 2

        causal_mask = t_raw <= eval_mjd
        t_causal = t_raw[causal_mask]
        y_causal = y_raw[causal_mask]
        dy_causal = dy_raw[causal_mask]

        # Extended data for evaluation (includes future)
        extended_mask = t_raw <= (eval_mjd + future_buffer)
        t_extended = t_raw[extended_mask]
        y_extended = y_raw[extended_mask]
        dy_extended = dy_raw[extended_mask]

        # ---------------------------------------------------------------------
        # 2. Rebin causal data to uniform grid
        # ---------------------------------------------------------------------
        nbins_causal = int((t_causal.max() - t_causal.min()) / BIN_SIZE)
        if nbins_causal < WINDOW_SIZE + LAG_TIME + horizon + 10:
            # Not enough data
            return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, time.time() - start_time)

        t_rebin, y_rebin, dy_rebin = rebin_timeseries(t_causal, y_causal, dy_causal, nbins_causal)

        # Rebin extended data (for evaluation)
        nbins_extended = int((t_extended.max() - t_extended.min()) / BIN_SIZE)
        t_rebin_ext, y_rebin_ext, dy_rebin_ext = rebin_timeseries(t_extended, y_extended, dy_extended, nbins_extended)

        # ---------------------------------------------------------------------
        # 3. First GP fit
        # ---------------------------------------------------------------------
        GPR_list, boundary_list = fit_sliding_window_gpr(
            t=t_rebin, y=y_rebin, dy=dy_rebin,
            n_samples=N_GP_SAMPLES, step_size=STEP_SIZE,
            overlap_factor=OVERLAP_FACTOR, length_scale=LENGTH_SCALE
        )

        t_axis = np.linspace(t_rebin.min(), t_rebin.max(), nbins_causal)
        Y_mean, Y_std = compute_mean_prediction(GPR_list, boundary_list, t_axis, l_factor=L_FACTOR)

        # ---------------------------------------------------------------------
        # 4. Detect and remove outliers
        # ---------------------------------------------------------------------
        inliers, outliers, std_resid = detect_outliers(
            t_rebin, y_rebin, dy_rebin, t_axis, Y_mean, sigma_thresh=SIGMA_THRESHOLD
        )

        t_in, y_in, dy_in = t_rebin[inliers], y_rebin[inliers], dy_rebin[inliers]

        if len(t_in) < WINDOW_SIZE + LAG_TIME + horizon + 10:
            return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, time.time() - start_time)

        # ---------------------------------------------------------------------
        # 5. Refit GP on clean data
        # ---------------------------------------------------------------------
        GPR_clean, boundary_clean = fit_sliding_window_gpr(
            t=t_in, y=y_in, dy=dy_in,
            n_samples=N_GP_SAMPLES, step_size=STEP_SIZE,
            overlap_factor=OVERLAP_FACTOR, length_scale=LENGTH_SCALE
        )

        t_uniform = np.arange(t_in.min(), t_in.max() + BIN_SIZE, BIN_SIZE)
        Y_gp, Y_gp_std = compute_mean_prediction(GPR_clean, boundary_clean, t_uniform, l_factor=L_FACTOR)

        # Remove NaN edges
        valid_gp = ~np.isnan(Y_gp)
        t_uniform, Y_gp, Y_gp_std = t_uniform[valid_gp], Y_gp[valid_gp], Y_gp_std[valid_gp]

        if len(Y_gp) < WINDOW_SIZE + LAG_TIME + horizon + 10:
            return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, time.time() - start_time)

        # ---------------------------------------------------------------------
        # 6. Build Hankel matrices
        # ---------------------------------------------------------------------
        H_X = build_hankel_matrix(Y_gp[:-LAG_TIME], WINDOW_SIZE)
        H_Y = build_hankel_matrix(Y_gp[LAG_TIME:], WINDOW_SIZE)
        H_X_err = build_hankel_matrix(Y_gp_std[:-LAG_TIME], WINDOW_SIZE)
        H_Y_err = build_hankel_matrix(Y_gp_std[LAG_TIME:], WINDOW_SIZE)
        H_time = build_hankel_matrix(t_uniform[:-LAG_TIME], WINDOW_SIZE)
        H_time_Y = build_hankel_matrix(t_uniform[LAG_TIME:], WINDOW_SIZE)

        # Remove NaN rows
        valid_rows = ~(np.isnan(H_X).any(axis=1) | np.isnan(H_Y).any(axis=1) |
                       np.isnan(H_X_err).any(axis=1) | np.isnan(H_Y_err).any(axis=1))
        H_X, H_Y = H_X[valid_rows], H_Y[valid_rows]
        H_X_err, H_Y_err = H_X_err[valid_rows], H_Y_err[valid_rows]
        H_time = H_time[valid_rows]
        H_time_Y = H_time_Y[valid_rows]

        if H_X.shape[0] < horizon + 10:
            return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, time.time() - start_time)

        # ---------------------------------------------------------------------
        # 7. Compute EDMD-WLS
        # ---------------------------------------------------------------------
        X_dict = FourierDictionary(n_frequencies=N_FREQUENCIES)
        K_eigvals, K_eigvecs, K, G = edmd_wls(
            H_X, H_Y, H_X_err, H_Y_err, dictionary=X_dict, rank_cut=0
        )

        # Lift data
        psi_X = X_dict(H_X)
        psi_Y = X_dict(H_Y)
        n_features = K_eigvecs.shape[1]

        # ---------------------------------------------------------------------
        # 8. Prepare training data
        # ---------------------------------------------------------------------
        indicator_train = transition_indicator_function(H_Y[:,-1], threshold=FLUX_THRESHOLD, interval=horizon)
        future_flux_train = future_flux_function(H_Y[:,-1], interval=horizon)

        # Create torch datasets
        torch_eigenfunc_ind, torch_indicator = create_torch_dataset(psi_Y, K_eigvecs, indicator_train)

        # For flux: manual projection
        eigenfunctions_flux = (psi_Y[:-horizon] @ K_eigvecs).real
        X_flux_train = torch.tensor(eigenfunctions_flux, dtype=torch.float32)
        Y_flux_train = torch.tensor(future_flux_train, dtype=torch.float32)

        # ---------------------------------------------------------------------
        # 9. Train neural networks
        # ---------------------------------------------------------------------
        # Indicator model
        indicator_model = TimeSeriesNet(input_dim=n_features, hidden_dim=3*n_features, output_dim=1)
        indicator_loss_history = train_nn_with_history(
            indicator_model, torch_eigenfunc_ind, torch_indicator,
            N_EPOCHS, LR, is_multioutput=False
        )
        indicator_model.eval()

        # Flux model
        flux_model = TimeSeriesNet(input_dim=n_features, hidden_dim=3*n_features, output_dim=horizon)
        flux_loss_history = train_nn_with_history(
            flux_model, X_flux_train, Y_flux_train,
            N_EPOCHS, LR, is_multioutput=True
        )
        flux_model.eval()

        # ---------------------------------------------------------------------
        # 10. Make predictions from present state
        # ---------------------------------------------------------------------
        # Build prediction Hankel matrix (using all GP data)
        H_pred = build_hankel_matrix(Y_gp, WINDOW_SIZE)
        H_time_pred = build_hankel_matrix(t_uniform, WINDOW_SIZE)

        valid_pred_rows = ~np.isnan(H_pred).any(axis=1)
        valid_and_before_present = valid_pred_rows & (H_time_pred[:, -1] <= eval_mjd)

        if not valid_and_before_present.any():
            return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, time.time() - start_time)

        present_idx = np.where(valid_and_before_present)[0][-1]
        present_time = H_time_pred[present_idx, -1]
        current_flux = H_pred[present_idx, -1]  # For null model

        # Lift prediction Hankel to observable space
        psi_pred = X_dict(H_pred)
        psi_present = psi_pred[present_idx:present_idx+1]

        # Flux forecast
        torch_present = create_single_torch_dataset(psi_present, K_eigvecs)
        with torch.no_grad():
            forecast_flux = flux_model(torch_present).numpy().flatten()

        # Indicator forecast
        with torch.no_grad():
            forecast_indicator = indicator_model(torch_present).numpy().clip(0, 1).flatten()[0]

        # Time axis for flux predictions
        t_forecast_flux = present_time + np.arange(1, horizon + 1) * BIN_SIZE

        # ---------------------------------------------------------------------
        # 11. Get true future values from extended rebinned data
        # ---------------------------------------------------------------------
        true_flux_future = []
        for t in t_forecast_flux:
            idx = np.argmin(np.abs(t_rebin_ext - t))
            if abs(t_rebin_ext[idx] - t) <= BIN_SIZE:
                true_flux_future.append(y_rebin_ext[idx])
            else:
                true_flux_future.append(np.nan)
        true_flux_future = np.array(true_flux_future)

        # True indicator
        indicator_ext = transition_indicator_function(y_rebin_ext, threshold=FLUX_THRESHOLD, interval=horizon)
        ext_idx = np.argmin(np.abs(t_rebin_ext - present_time))
        if ext_idx < len(indicator_ext):
            true_indicator = indicator_ext[ext_idx]
        else:
            true_indicator = np.nan

        # Null model prediction (flat current flux)
        null_pred = np.full(horizon, current_flux)

        computation_time = time.time() - start_time

        return {
            'flux_pred': forecast_flux,
            'flux_true': true_flux_future,
            'indicator_pred': forecast_indicator,
            'indicator_true': true_indicator,
            'null_pred': null_pred,
            'computation_time': computation_time,
            'indicator_loss_history': indicator_loss_history,
            'flux_loss_history': flux_loss_history,
            'horizon': horizon,
            'eval_mjd': eval_mjd,
            'horizon_idx': horizon_idx,
            'eval_idx': eval_idx,
            'success': True
        }

    except Exception as e:
        computation_time = time.time() - start_time
        return _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, computation_time, error=str(e))


def _empty_result(horizon, eval_mjd, horizon_idx, eval_idx, computation_time, error=None):
    """Return empty result dict when evaluation fails."""
    return {
        'flux_pred': np.full(horizon, np.nan),
        'flux_true': np.full(horizon, np.nan),
        'indicator_pred': np.nan,
        'indicator_true': np.nan,
        'null_pred': np.full(horizon, np.nan),
        'computation_time': computation_time,
        'indicator_loss_history': [],
        'flux_loss_history': [],
        'horizon': horizon,
        'eval_mjd': eval_mjd,
        'horizon_idx': horizon_idx,
        'eval_idx': eval_idx,
        'success': False,
        'error': error
    }


# =============================================================================
# AGGREGATION FUNCTIONS
# =============================================================================

def compute_roc_with_auc(results, horizon):
    """Compute ROC curve and AUC for a specific horizon."""
    preds = [r['indicator_pred'] for r in results
             if r['horizon'] == horizon and r['success'] and not np.isnan(r['indicator_pred'])]
    trues = [r['indicator_true'] for r in results
             if r['horizon'] == horizon and r['success'] and not np.isnan(r['indicator_true'])]

    if len(preds) < 2 or len(set(trues)) < 2:
        return None, None, None, np.nan

    fpr, tpr, thresholds = roc_curve(trues, preds)
    auc_score = auc(fpr, tpr)
    return fpr, tpr, thresholds, auc_score


def compute_per_step_mse(results, horizon):
    """Compute MSE at each prediction step for a horizon."""
    flux_preds = [r['flux_pred'] for r in results if r['horizon'] == horizon and r['success']]
    flux_trues = [r['flux_true'] for r in results if r['horizon'] == horizon and r['success']]
    null_preds = [r['null_pred'] for r in results if r['horizon'] == horizon and r['success']]

    if len(flux_preds) == 0:
        return np.full(horizon, np.nan), np.full(horizon, np.nan)

    flux_preds = np.array(flux_preds)
    flux_trues = np.array(flux_trues)
    null_preds = np.array(null_preds)

    # Handle NaN values
    model_mse_per_step = np.nanmean((flux_preds - flux_trues)**2, axis=0)
    null_mse_per_step = np.nanmean((null_preds - flux_trues)**2, axis=0)

    return model_mse_per_step, null_mse_per_step


def compute_dm_test_per_horizon(results, horizon):
    """Compute Diebold-Mariano test for a specific horizon."""
    flux_preds = [r['flux_pred'] for r in results if r['horizon'] == horizon and r['success']]
    flux_trues = [r['flux_true'] for r in results if r['horizon'] == horizon and r['success']]
    null_preds = [r['null_pred'] for r in results if r['horizon'] == horizon and r['success']]

    if len(flux_preds) == 0:
        return np.nan, np.nan

    # Flatten all predictions and compute errors
    model_errors = []
    null_errors = []

    for pred, true, null in zip(flux_preds, flux_trues, null_preds):
        valid = ~np.isnan(pred) & ~np.isnan(true) & ~np.isnan(null)
        model_errors.extend((pred[valid] - true[valid]).tolist())
        null_errors.extend((null[valid] - true[valid]).tolist())

    if len(model_errors) < 2:
        return np.nan, np.nan

    model_errors = np.array(model_errors)
    null_errors = np.array(null_errors)

    return diebold_mariano_test(model_errors, null_errors, h=horizon)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_roc_curves(roc_data, save_path):
    """Plot ROC curves for all horizons with AUC in legend."""
    plt.figure(figsize=(8, 6))

    for horizon, label in zip(HORIZONS, HORIZON_LABELS):
        if horizon in roc_data and roc_data[horizon][0] is not None:
            fpr, tpr, _, auc_val = roc_data[horizon]
            plt.plot(fpr, tpr, linewidth=2, label=f'{label} (AUC={auc_val:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves by Prediction Horizon', fontsize=14)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_mse_vs_horizon(mse_data, save_path):
    """Plot aggregate MSE comparison: model vs null."""
    plt.figure(figsize=(8, 6))

    horizons_days = [h * BIN_SIZE for h in HORIZONS]
    model_mse = [np.nanmean(mse_data[h][0]) for h in HORIZONS]
    null_mse = [np.nanmean(mse_data[h][1]) for h in HORIZONS]

    x = np.arange(len(HORIZONS))
    width = 0.35

    plt.bar(x - width/2, model_mse, width, label='Model', color='steelblue')
    plt.bar(x + width/2, null_mse, width, label='Null (flat)', color='coral')

    plt.xlabel('Prediction Horizon', fontsize=12)
    plt.ylabel('MSE', fontsize=12)
    plt.title('Model vs Null MSE by Prediction Horizon', fontsize=14)
    plt.xticks(x, HORIZON_LABELS)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_mse_per_step(mse_data, save_path):
    """Plot per-step MSE showing error growth."""
    plt.figure(figsize=(10, 6))

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(HORIZONS)))

    for i, (horizon, label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        model_mse, null_mse = mse_data[horizon]
        steps = np.arange(1, horizon + 1) * BIN_SIZE
        plt.plot(steps, model_mse, 'o-', color=colors[i], linewidth=2,
                 markersize=6, label=f'{label} (model)')
        plt.plot(steps, null_mse, 's--', color=colors[i], alpha=0.5,
                 linewidth=1.5, markersize=4, label=f'{label} (null)')

    plt.xlabel('Prediction Step (days)', fontsize=12)
    plt.ylabel('MSE', fontsize=12)
    plt.title('Per-Step MSE: Error Growth with Prediction Horizon', fontsize=14)
    plt.legend(loc='upper left', fontsize=9, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_losses(results, save_path, n_samples=4):
    """Plot sample training loss curves."""
    # Get successful results with loss histories
    valid_results = [r for r in results if r['success'] and len(r['indicator_loss_history']) > 0]

    if len(valid_results) == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    sample_indices = np.linspace(0, len(valid_results)-1, min(n_samples, len(valid_results)), dtype=int)

    for ax, idx in zip(axes.flat, sample_indices):
        r = valid_results[idx]
        epochs = np.arange(len(r['indicator_loss_history'])) * 500
        ax.plot(epochs, r['indicator_loss_history'], label='Indicator', linewidth=1.5)
        ax.plot(epochs, r['flux_loss_history'], label='Flux', linewidth=1.5)
        ax.set_title(f"Horizon={r['horizon']} steps, MJD={r['eval_mjd']:.0f}", fontsize=10)
        ax.set_xlabel('Epoch', fontsize=9)
        ax.set_ylabel('Loss', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

    plt.suptitle('Sample NN Training Loss Curves', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("CAUSAL FORECAST EVALUATION")
    print("=" * 60)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data ONCE (outside parallel loop)
    print("\nLoading data...")
    df = read_time_series_data(DATA_FILE)
    t_raw = df['Time'].values
    y_raw = df['Flux'].values
    dy_raw = df['Flux_Error'].values

    print(f"Total data points: {len(t_raw)}")
    print(f"Time range: {t_raw.min():.1f} to {t_raw.max():.1f} MJD")

    # Calculate evaluation MJDs (50 points from 1/3 to near end)
    t_min, t_max = t_raw.min(), t_raw.max()
    eval_start = t_min + (t_max - t_min) * EVAL_START_FRACTION
    eval_end = t_max - max(HORIZONS) * BIN_SIZE * 3  # Leave room for future
    eval_mjds = np.linspace(eval_start, eval_end, N_EVAL_POINTS)

    print(f"\nEvaluation range: {eval_start:.1f} to {eval_end:.1f} MJD")
    print(f"Number of evaluation points: {N_EVAL_POINTS}")
    print(f"Horizons: {HORIZONS} steps ({HORIZON_LABELS})")
    print(f"Workers: {N_WORKERS}")

    # Create task list (just indices, data is shared via initializer)
    tasks = []
    for h_idx, horizon in enumerate(HORIZONS):
        for e_idx, mjd in enumerate(eval_mjds):
            tasks.append((horizon, mjd, h_idx, e_idx))  # No data arrays!

    total = len(tasks)
    print(f"\nTotal evaluations: {total}")
    print("\n" + "=" * 60)
    print("RUNNING EVALUATIONS")
    print("=" * 60 + "\n")

    # Run with progress output
    results = []
    start_total = time.time()

    if N_WORKERS == 1:
        # Single worker: run sequentially without Pool (uses full multi-threading)
        _SHARED_DATA['t_raw'] = t_raw
        _SHARED_DATA['y_raw'] = y_raw
        _SHARED_DATA['dy_raw'] = dy_raw

        for i, task in enumerate(tasks):
            result = evaluate_single_point(task)
            results.append(result)
            h_idx = result['horizon_idx']
            e_idx = result['eval_idx']
            pct = 100 * (i + 1) / total
            status = "OK" if result['success'] else "FAIL"
            elapsed = time.time() - start_total
            print(f"[{i+1:3d}/{total}] {pct:5.1f}% | H{h_idx+1} ({HORIZONS[h_idx]:2d}st) E{e_idx+1:2d} | "
                  f"{status} | {elapsed/60:.1f}m elapsed", flush=True)
    else:
        # Multi-process: use Pool with thread limiting (set at script top)
        with Pool(N_WORKERS, initializer=_init_worker, initargs=(t_raw, y_raw, dy_raw)) as pool:
            # Use imap_unordered with chunksize=1 for immediate output
            for i, result in enumerate(pool.imap_unordered(evaluate_single_point, tasks, chunksize=1)):
                results.append(result)
                h_idx = result['horizon_idx']
                e_idx = result['eval_idx']
                pct = 100 * (i + 1) / total
                status = "OK" if result['success'] else "FAIL"
                elapsed = time.time() - start_total
                print(f"[{i+1:3d}/{total}] {pct:5.1f}% | H{h_idx+1} ({HORIZONS[h_idx]:2d}st) E{e_idx+1:2d} | "
                      f"{status} | {elapsed/60:.1f}m elapsed", flush=True)

    elapsed_total = time.time() - start_total
    print(f"\nTotal time: {elapsed_total/60:.1f} minutes")

    # Count successes
    n_success = sum(1 for r in results if r['success'])
    print(f"Successful evaluations: {n_success}/{total}")

    # -------------------------------------------------------------------------
    # AGGREGATION AND ANALYSIS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("AGGREGATING RESULTS")
    print("=" * 60)

    # Compute ROC curves and AUC
    print("\nComputing ROC curves...")
    roc_data = {}
    for horizon in HORIZONS:
        fpr, tpr, thresholds, auc_score = compute_roc_with_auc(results, horizon)
        roc_data[horizon] = (fpr, tpr, thresholds, auc_score)
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        print(f"  {label}: AUC = {auc_score:.3f}" if not np.isnan(auc_score) else f"  {label}: AUC = N/A")

    # Compute per-step MSE
    print("\nComputing per-step MSE...")
    mse_data = {}
    for horizon in HORIZONS:
        model_mse, null_mse = compute_per_step_mse(results, horizon)
        mse_data[horizon] = (model_mse, null_mse)
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        print(f"  {label}: Model MSE = {np.nanmean(model_mse):.4f}, Null MSE = {np.nanmean(null_mse):.4f}")

    # Compute DM test
    print("\nComputing Diebold-Mariano tests...")
    dm_results = {}
    for horizon in HORIZONS:
        dm_stat, p_value = compute_dm_test_per_horizon(results, horizon)
        dm_results[horizon] = (dm_stat, p_value)
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        sig = "*" if p_value < 0.05 else ""
        print(f"  {label}: DM = {dm_stat:.3f}, p = {p_value:.4f} {sig}")

    # -------------------------------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    # Save raw results
    with open(os.path.join(OUTPUT_DIR, 'evaluation_results.pkl'), 'wb') as f:
        pickle.dump(results, f)
    print(f"  Saved: evaluation_results.pkl")

    # Save ROC data
    roc_rows = []
    for horizon in HORIZONS:
        fpr, tpr, thresholds, auc_score = roc_data[horizon]
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        if fpr is not None:
            for f, t, th in zip(fpr, tpr, thresholds):
                roc_rows.append({'horizon': horizon, 'horizon_label': label,
                                 'fpr': f, 'tpr': t, 'threshold': th, 'auc': auc_score})
    pd.DataFrame(roc_rows).to_csv(os.path.join(OUTPUT_DIR, 'roc_data.csv'), index=False)
    print(f"  Saved: roc_data.csv")

    # Save MSE data
    mse_rows = []
    for horizon in HORIZONS:
        model_mse, null_mse = mse_data[horizon]
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        for step in range(horizon):
            mse_rows.append({
                'horizon': horizon, 'horizon_label': label,
                'step': step + 1, 'step_days': (step + 1) * BIN_SIZE,
                'model_mse': model_mse[step], 'null_mse': null_mse[step]
            })
    pd.DataFrame(mse_rows).to_csv(os.path.join(OUTPUT_DIR, 'mse_data.csv'), index=False)
    print(f"  Saved: mse_data.csv")

    # Save DM test results
    dm_rows = []
    for horizon in HORIZONS:
        dm_stat, p_value = dm_results[horizon]
        label = HORIZON_LABELS[HORIZONS.index(horizon)]
        dm_rows.append({
            'horizon': horizon, 'horizon_label': label,
            'dm_statistic': dm_stat, 'p_value': p_value,
            'significant_0.05': p_value < 0.05 if not np.isnan(p_value) else False
        })
    pd.DataFrame(dm_rows).to_csv(os.path.join(OUTPUT_DIR, 'dm_test_results.csv'), index=False)
    print(f"  Saved: dm_test_results.csv")

    # Save timing summary
    timing_rows = []
    for r in results:
        timing_rows.append({
            'horizon': r['horizon'], 'eval_mjd': r['eval_mjd'],
            'computation_time': r['computation_time'], 'success': r['success']
        })
    pd.DataFrame(timing_rows).to_csv(os.path.join(OUTPUT_DIR, 'timing_summary.csv'), index=False)
    print(f"  Saved: timing_summary.csv")

    # -------------------------------------------------------------------------
    # GENERATE PLOTS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)

    plot_roc_curves(roc_data, os.path.join(OUTPUT_DIR, 'roc_curves.png'))
    print(f"  Saved: roc_curves.png")

    plot_mse_vs_horizon(mse_data, os.path.join(OUTPUT_DIR, 'mse_vs_horizon.png'))
    print(f"  Saved: mse_vs_horizon.png")

    plot_mse_per_step(mse_data, os.path.join(OUTPUT_DIR, 'mse_per_step.png'))
    print(f"  Saved: mse_per_step.png")

    plot_training_losses(results, os.path.join(OUTPUT_DIR, 'training_losses.png'))
    print(f"  Saved: training_losses.png")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"\nAll results saved to: {OUTPUT_DIR}/")
