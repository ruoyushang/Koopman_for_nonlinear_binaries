#!/usr/bin/env python
"""
Flux Prediction Evaluation Script

Evaluates the Koopman/EDMD flux prediction performance across transition points,
comparing against a persistence (null) model.

Outputs:
- MSPE vs horizon plots for each shift
- MSPE bar comparison
- DM test statistics and p-values
- Skill score plots
- Individual trajectory plots (125 total)
- Results dictionary (.npy) and summary table (.csv)

Usage:
    conda activate koopman2
    python evaluate_flux_prediction.py
"""

# Thread limiting for multiprocessing - must be set BEFORE numpy/torch imports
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
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import time
import warnings
warnings.filterwarnings('ignore')

from koopman_tools.data_utils import read_time_series_data, rebin_timeseries
from koopman_tools.dict_utils import FourierDictionary, PolynomialDictionary, ConcatDictionary
from koopman_tools.gp_utils import fit_sliding_window_gpr, compute_mean_prediction, detect_outliers
from koopman_tools.edmd_utils import edmd_wls
from koopman_tools.torch_utils import TimeSeriesNet
from koopman_tools.eval_utils import dm_test

# =============================================================================
# HYPERPARAMETERS (from notebook - DO NOT CHANGE)
# =============================================================================

# GP/EDMD parameters
BIN_SIZE = 2
WINDOW_SIZE = 20
N_GP_SAMPLES = 5
STEP_SIZE = 30
OVERLAP_FACTOR = 5
LENGTH_SCALE = 10
L_FACTOR = 0.5
SIGMA_THRESHOLD = 5
N_SAMPLERS = 100
N_EPOCHS = 5000
LR = 1e-4
LAG_TIME = 1

# Prediction settings
FORWARD_STEPS = 50  # 50 steps = 100 days with bin_size=2
SHIFTS = [15, 7, 3, 0, -3, -7, -15]  # Steps relative to transition
AR_ORDER = 20  # Order of AR model baseline
N_TOP_TRANSITIONS = 25
MJD_THRESHOLD = 54000  # Only consider transitions past this MJD

# Parallelization
N_WORKERS = _N_WORKERS

# Data file
DATA_FILE = "./validation_data/4u1705_combined.txt"

# Output directory
OUTPUT_DIR = "/Users/ericmiao/Documents/Research/Koopman operator/paper_figures/eval_plots"

# =============================================================================
# GLOBAL DATA (shared across workers to avoid pickling overhead)
# =============================================================================
_SHARED_DATA = {}

def _init_worker(shared_dict):
    """Initialize worker with shared data (called once per worker)."""
    import torch
    torch.set_num_threads(1)  # Limit PyTorch threading in workers
    global _SHARED_DATA
    _SHARED_DATA = shared_dict.copy()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def build_hankel_matrix(time, data, error, window_size):
    """
    Builds a Hankel matrix from a 1D time series data.
    (Exact code from notebook)
    """
    n_samples = len(data)

    hankel_matrix_time = np.zeros((n_samples - window_size + 1, window_size))
    for i in range(n_samples - window_size + 1):
        hankel_matrix_time[i, :] = time[i : i + window_size]

    hankel_matrix_data = np.zeros((n_samples - window_size + 1, window_size))
    for i in range(n_samples - window_size + 1):
        hankel_matrix_data[i, :] = data[i : i + window_size]

    hankel_matrix_error = np.zeros((n_samples - window_size + 1, window_size))
    for i in range(n_samples - window_size + 1):
        hankel_matrix_error[i, :] = error[i : i + window_size]

    return hankel_matrix_data, hankel_matrix_error, hankel_matrix_time


def filter_and_rebin(t, y, dy, t_start, t_end, bin_size):
    """Filter and rebin time series (exact code from notebook)."""
    mask_to_keep = t <= t_end
    t_filtered = t[mask_to_keep]
    y_filtered = y[mask_to_keep]
    dy_filtered = dy[mask_to_keep]

    mask_to_keep = t_filtered >= t_start
    t_filtered = t_filtered[mask_to_keep]
    y_filtered = y_filtered[mask_to_keep]
    dy_filtered = dy_filtered[mask_to_keep]

    if len(t_filtered) == 0:
        return None, None, None

    nbins = int((np.max(t_filtered) - np.min(t_filtered)) / bin_size)
    if nbins <= 0:
        return None, None, None

    t_rebin, y_rebin, dy_rebin = rebin_timeseries(t_filtered, y_filtered, dy_filtered, nbins)

    return t_rebin, y_rebin, dy_rebin


def local_maxima_indices(x):
    """Find indices of local maxima (exact code from notebook)."""
    x = np.asarray(x)
    return np.where((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]))[0] + 1


def find_transition_time_points(flux, time):
    """
    Find transition time points by variance (exact code from notebook).
    Returns list of transition MJDs sorted by variance (descending).
    """
    timescale = 10.  # days
    timescale_nbins = int(timescale / (time[1] - time[0]))

    fvar = np.zeros_like(flux)
    fmean = np.zeros_like(flux)
    for i in range(0, len(flux)):
        fmean[i] = np.mean(flux[max(0, i-5):min(i+5, len(flux))])
        fvar[i] = np.var(flux[max(0, i-timescale_nbins):min(i+timescale_nbins, len(flux))] - fmean[i])

    top_n_indices = local_maxima_indices(fvar)
    sorted_top_n_indices = top_n_indices[np.argsort(fvar[top_n_indices])]
    sorted_top_n_indices_desc = sorted_top_n_indices[::-1]

    n_frames = len(sorted_top_n_indices_desc)
    transition_frame = []

    for t in range(0, n_frames):
        if flux[sorted_top_n_indices_desc[t]-1] > 0.:
            x = time[sorted_top_n_indices_desc[t]-1]
        else:
            x = time[sorted_top_n_indices_desc[t]]
        transition_frame.append(x)

    return transition_frame


def estimate_derivative_backward_finite_difference(X_segment, dt):
    """Estimate derivative using backward finite difference (from data_utils)."""
    if X_segment.ndim == 1:
        X_segment = X_segment.reshape(-1, 1)
    m, n = X_segment.shape
    Xdot_est = np.zeros_like(X_segment)
    if m > 1:
        Xdot_est[1:, :] = (X_segment[1:, :] - X_segment[:-1, :]) / dt
        Xdot_est[0, :] = Xdot_est[1, :]
    return Xdot_est


# =============================================================================
# WORKER FUNCTION
# =============================================================================

def evaluate_single_point(args):
    """
    Worker function to evaluate a single (transition, shift) combination.

    Returns dict with:
    - Koopman predictions and errors
    - Null model predictions and errors
    - Squared errors for each horizon
    - Metadata for plotting
    """
    transition_mjd, shift, trans_idx, shift_idx = args

    start_time = time.time()

    # Get shared data
    t_origin = _SHARED_DATA['t_origin']
    y_origin = _SHARED_DATA['y_origin']
    dy_origin = _SHARED_DATA['dy_origin']
    t_axis_full = _SHARED_DATA['t_axis_full']
    Y_mean_full = _SHARED_DATA['Y_mean_full']
    inverse_model_state = _SHARED_DATA['inverse_model_state']
    X_dict = _SHARED_DATA['X_dict']

    try:
        # Compute training end time
        train_mjd_end = transition_mjd + (shift + 1.0) * BIN_SIZE
        mjd_start = 0

        # Filter and rebin data
        t_rebin, y_rebin, dy_rebin = filter_and_rebin(
            t_origin, y_origin, dy_origin, mjd_start, train_mjd_end, BIN_SIZE
        )

        if t_rebin is None or len(t_rebin) < WINDOW_SIZE + FORWARD_STEPS:
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "Insufficient data")

        # Extended rebin for comparison with ground truth
        t_rebin_ext, y_rebin_ext, dy_rebin_ext = filter_and_rebin(
            t_origin, y_origin, dy_origin,
            mjd_start + FORWARD_STEPS * BIN_SIZE,
            train_mjd_end + FORWARD_STEPS * BIN_SIZE,
            BIN_SIZE
        )

        if t_rebin_ext is None:
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "Insufficient extended data")

        # Create time axis for GP
        t_min = t_rebin.min()
        t_max = t_rebin.max()
        nbins = int((t_max - t_min) / BIN_SIZE)
        if nbins <= WINDOW_SIZE:
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "Insufficient bins")
        t_axis = np.linspace(t_min, t_max, nbins)

        # Detect outliers using global GP
        inliers, outliers, std_resid = detect_outliers(
            t_rebin, y_rebin, dy_rebin,
            t_axis_full, Y_mean_full,
            sigma_thresh=SIGMA_THRESHOLD
        )
        t_in = t_rebin[inliers]
        y_in = y_rebin[inliers]
        dy_in = dy_rebin[inliers]

        if len(t_in) < WINDOW_SIZE + FORWARD_STEPS:
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "Insufficient inlier data")

        # Fit sliding window GP
        GPR_train, boundary_train = fit_sliding_window_gpr(
            n_samples=N_GP_SAMPLES,
            step_size=STEP_SIZE,
            overlap_factor=OVERLAP_FACTOR,
            t=t_in,
            y=y_in,
            dy=dy_in,
            length_scale=LENGTH_SCALE
        )

        Y_mean_train, Y_std_train = compute_mean_prediction(
            GPR_train, boundary_train, t_axis,
            l_factor=L_FACTOR
        )

        # Define past and future data
        P_data = Y_mean_train[:-LAG_TIME]
        P_error = Y_std_train[:-LAG_TIME]
        P_time = t_axis[:-LAG_TIME]

        F_data = Y_mean_train[LAG_TIME:]
        F_error = Y_std_train[LAG_TIME:]
        F_time = t_axis[LAG_TIME:]

        # Check for NaN
        if np.isnan(P_data).any() or np.isnan(F_data).any():
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "NaN in GP predictions")

        # Build Hankel matrices
        H_P, H_P_error, H_Tp = build_hankel_matrix(P_time, P_data, P_error, WINDOW_SIZE)
        H_F, H_F_error, H_Tf = build_hankel_matrix(F_time, F_data, F_error, WINDOW_SIZE)

        if np.isnan(H_P).any() or np.isnan(H_F).any():
            return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                               time.time() - start_time, "NaN in Hankel matrices")

        # EDMD analysis
        K_eigvals, K_eigvecs, K, G = edmd_wls(
            H_P, H_F,
            H_P_error, H_F_error,
            dictionary=X_dict,
            rank_cut=0
        )

        # Reconstruct inverse model from state dict
        n_features = K_eigvecs.shape[0]
        inverse_model = TimeSeriesNet(
            input_dim=n_features,
            hidden_dim=3*n_features,
            output_dim=WINDOW_SIZE
        )
        inverse_model.load_state_dict(inverse_model_state)
        inverse_model.eval()

        # Get last observed flux for null model (persistence)
        last_observed_flux = H_F[-1, -1]

        # Training data for plotting
        X_time_plot = H_Tf[:, -1]
        Y_plot = H_F[:, -1]

        # Single forward propagation (no Monte Carlo ensemble for error bars)
        new_Y_plot = np.zeros(Y_plot.shape[0] + FORWARD_STEPS)
        new_Y_plot[:-FORWARD_STEPS] = Y_plot[:]

        # Forward propagate without perturbation
        H_F_alt = H_F.copy()
        for i in range(1, 1 + FORWARD_STEPS):
            psi_F_train = X_dict(H_F_alt)
            psi_Fp_test = psi_F_train.copy()
            psi_Fp_final = psi_F_train.copy()

            for j in range(i):
                psi_Fp_test[:, :] = (psi_Fp_final @ K)[:, :]
                psi_Fp_final[:-1, :] = psi_Fp_final[1:, :]
                psi_Fp_final[-1, :] = psi_Fp_test[-1, :]

            torch_psi_Fp_final = torch.tensor(psi_Fp_final, dtype=torch.float32)
            H_Fp_test = inverse_model(torch_psi_Fp_final).detach().numpy()
            new_Y_plot[X_time_plot.shape[0] + i - 1] = H_Fp_test[-1, -1]

        # Error bars disabled (set to zero)
        new_dY_plot = np.zeros_like(new_Y_plot)

        # Monte Carlo ensemble for error bar calculation
        # Pdot_data = P_data[1:] - P_data[:-1]
        # P_data_var = np.var(P_data)
        # Pdot_data_var = np.var(Pdot_data)
        #
        # hist_nbins = 6
        # desired_range = [
        #     [-3.*P_data_var, 3.*P_data_var],
        #     [-3.*Pdot_data_var, 3.*Pdot_data_var]
        # ]
        # Hist_state_density, p_edges, pdot_edges = np.histogram2d(
        #     P_data[:-1], Pdot_data[:], bins=hist_nbins, range=desired_range
        # )
        #
        # weights = np.ones((N_SAMPLERS))
        # new_Y_plot_alt = np.zeros((N_SAMPLERS, Y_plot.shape[0] + FORWARD_STEPS))
        #
        # for s in range(N_SAMPLERS):
        #     new_Y_plot_alt[s, :-FORWARD_STEPS] = Y_plot[:]
        #     epsilon = np.random.normal() * 0.5
        #     F_data_alt = F_data.copy()
        #     F_data_alt[-1] = F_data[-1] + (epsilon * F_error)[-1]
        #     H_F_alt, H_F_error_alt, H_Tf_alt = build_hankel_matrix(
        #         F_time, F_data_alt, F_error, WINDOW_SIZE
        #     )
        #
        #     for i in range(1, 1 + FORWARD_STEPS):
        #         psi_F_train = X_dict(H_F_alt)
        #         psi_Fp_test = psi_F_train.copy()
        #         psi_Fp_final = psi_F_train.copy()
        #
        #         for j in range(i):
        #             psi_Fp_test[:, :] = (psi_Fp_final @ K)[:, :]
        #             psi_Fp_final[:-1, :] = psi_Fp_final[1:, :]
        #             psi_Fp_final[-1, :] = psi_Fp_test[-1, :]
        #
        #         torch_psi_Fp_final = torch.tensor(psi_Fp_final, dtype=torch.float32)
        #         H_Fp_test = inverse_model(torch_psi_Fp_final).detach().numpy()
        #         new_Y_plot_alt[s, X_time_plot.shape[0] + i - 1] = H_Fp_test[-1, -1]
        #
        # # Compute weighted mean and uncertainty
        # weighted_mean = np.average(new_Y_plot_alt, weights=weights, axis=0)
        # weighted_rms = np.sqrt(np.average(
        #     np.square(new_Y_plot_alt - weighted_mean), weights=weights, axis=0
        # ))
        #
        # new_Y_plot = weighted_mean
        # new_dY_plot = weighted_rms

        # Extract predictions for FORWARD_STEPS horizons
        koopman_predictions = new_Y_plot[-FORWARD_STEPS:]
        koopman_uncertainties = new_dY_plot[-FORWARD_STEPS:]

        # Get ground truth from extended rebin
        # Create time axis for predictions
        new_X_time_plot = np.zeros(Y_plot.shape[0] + FORWARD_STEPS)
        new_X_time_plot[:len(X_time_plot)] = X_time_plot[:]
        for i in range(1, 1 + FORWARD_STEPS):
            new_X_time_plot[len(X_time_plot) + i - 1] = X_time_plot[-1] + i * BIN_SIZE

        prediction_times = new_X_time_plot[-FORWARD_STEPS:]

        # Get ground truth values by interpolating extended data
        ground_truth = np.full(FORWARD_STEPS, np.nan)
        for h in range(FORWARD_STEPS):
            pred_time = prediction_times[h]
            # Find closest observation in extended data
            if t_rebin_ext is not None and len(t_rebin_ext) > 0:
                idx = np.argmin(np.abs(t_rebin_ext - pred_time))
                if np.abs(t_rebin_ext[idx] - pred_time) < BIN_SIZE:
                    ground_truth[h] = y_rebin_ext[idx]

        # Null model: persistence (last observed flux)
        null_predictions = np.full(FORWARD_STEPS, last_observed_flux)

        # AR(p) model baseline
        ar_predictions = np.full(FORWARD_STEPS, np.nan)
        if len(Y_plot) > AR_ORDER + 1:
            # Fit AR model using OLS
            # Build design matrix from lagged values
            X_ar = np.column_stack([Y_plot[AR_ORDER-i-1:-i-1] for i in range(AR_ORDER)])
            y_ar = Y_plot[AR_ORDER:]
            # OLS fit: coeffs = (X'X)^-1 X'y
            try:
                ar_coeffs = np.linalg.lstsq(X_ar, y_ar, rcond=None)[0]
                # Recursive prediction
                history = list(Y_plot[-AR_ORDER:])
                for h in range(FORWARD_STEPS):
                    pred = np.dot(ar_coeffs, history[-AR_ORDER:][::-1])
                    ar_predictions[h] = pred
                    history.append(pred)
            except:
                pass  # Keep NaN on failure

        # Compute squared errors
        koopman_se = (koopman_predictions - ground_truth) ** 2
        null_se = (null_predictions - ground_truth) ** 2
        ar_se = (ar_predictions - ground_truth) ** 2

        computation_time = time.time() - start_time

        return {
            'success': True,
            'transition_mjd': transition_mjd,
            'shift': shift,
            'trans_idx': trans_idx,
            'shift_idx': shift_idx,
            'train_mjd_end': train_mjd_end,
            'computation_time': computation_time,
            # Predictions
            'koopman_predictions': koopman_predictions,
            'koopman_uncertainties': koopman_uncertainties,
            'null_predictions': null_predictions,
            'ar_predictions': ar_predictions,
            'ground_truth': ground_truth,
            # Squared errors
            'koopman_se': koopman_se,
            'null_se': null_se,
            'ar_se': ar_se,
            # For plotting
            'X_time_plot': X_time_plot,
            'Y_plot': Y_plot,
            'new_X_time_plot': new_X_time_plot,
            'new_Y_plot': new_Y_plot,
            'new_dY_plot': new_dY_plot,
            't_rebin_ext': t_rebin_ext,
            'y_rebin_ext': y_rebin_ext,
            'dy_rebin_ext': dy_rebin_ext,
        }

    except Exception as e:
        return _empty_result(transition_mjd, shift, trans_idx, shift_idx,
                           time.time() - start_time, str(e))


def _empty_result(transition_mjd, shift, trans_idx, shift_idx, comp_time, error_msg):
    """Return empty result dict for failed evaluations."""
    return {
        'success': False,
        'transition_mjd': transition_mjd,
        'shift': shift,
        'trans_idx': trans_idx,
        'shift_idx': shift_idx,
        'train_mjd_end': np.nan,
        'computation_time': comp_time,
        'error': error_msg,
        'koopman_predictions': np.full(FORWARD_STEPS, np.nan),
        'koopman_uncertainties': np.full(FORWARD_STEPS, np.nan),
        'null_predictions': np.full(FORWARD_STEPS, np.nan),
        'ar_predictions': np.full(FORWARD_STEPS, np.nan),
        'ground_truth': np.full(FORWARD_STEPS, np.nan),
        'koopman_se': np.full(FORWARD_STEPS, np.nan),
        'null_se': np.full(FORWARD_STEPS, np.nan),
        'ar_se': np.full(FORWARD_STEPS, np.nan),
        'X_time_plot': None,
        'Y_plot': None,
        'new_X_time_plot': None,
        'new_Y_plot': None,
        'new_dY_plot': None,
        't_rebin_ext': None,
        'y_rebin_ext': None,
        'dy_rebin_ext': None,
    }


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def create_trajectory_plot(result, output_dir):
    """
    Create trajectory plot following exact conventions from notebook lines 275-298.
    """
    if not result['success'] or result['X_time_plot'] is None:
        return

    transition_mjd = result['transition_mjd']
    shift = result['shift']
    train_mjd_end = result['train_mjd_end']

    fig, axs = plt.subplots(1, 1, figsize=(8, 4))

    # Plot observations (extended range)
    t_rebin_ext = result['t_rebin_ext']
    y_rebin_ext = result['y_rebin_ext']
    dy_rebin_ext = result['dy_rebin_ext']

    if t_rebin_ext is not None:
        axs.errorbar(t_rebin_ext, y_rebin_ext, dy_rebin_ext,
                    marker='+', linestyle='none', color='black', alpha=0.5)

    # Plot predictions with uncertainty band
    new_X_time_plot = result['new_X_time_plot']
    new_Y_plot = result['new_Y_plot']
    new_dY_plot = result['new_dY_plot']

    if new_X_time_plot is not None:
        axs.plot(new_X_time_plot[-len(new_Y_plot):], new_Y_plot,
                color='red', marker='none', alpha=1.0, label="Koopman prediction")
        # --- COMMENTED OUT: Error band plotting (error bars disabled) ---
        # axs.fill_between(new_X_time_plot[-len(new_Y_plot):],
        #                 new_Y_plot - new_dY_plot,
        #                 new_Y_plot + new_dY_plot,
        #                 color='red', alpha=0.3)
        # --- END COMMENTED OUT ---

    # Plot AR predictions
    ar_predictions = result['ar_predictions']
    if new_X_time_plot is not None and not np.all(np.isnan(ar_predictions)):
        pred_times = new_X_time_plot[-FORWARD_STEPS:]
        axs.plot(pred_times, ar_predictions, color='blue', marker='none',
                alpha=1.0, label=f"AR({AR_ORDER})")

    # Plot training data
    X_time_plot = result['X_time_plot']
    Y_plot = result['Y_plot']
    axs.plot(X_time_plot, Y_plot, color='black', marker='none',
            linewidth=2, alpha=1.0, label="Past data")

    # Mark boundaries
    axs.axvline(x=X_time_plot[-1], color='blue', alpha=0.5, linestyle='--')
    axs.axvline(x=transition_mjd, color='green', alpha=0.5, linestyle='--')

    axs.set_xlabel("Time [MJD]", fontsize=12)
    axs.set_ylabel("Amplitude", fontsize=12)
    axs.legend(loc="best", fontsize=12)
    axs.tick_params(axis='both', labelsize=12)
    axs.set_ylim(bottom=-2., top=3.)
    axs.set_xlim(left=train_mjd_end - 2*FORWARD_STEPS*BIN_SIZE,
                right=train_mjd_end + FORWARD_STEPS*BIN_SIZE)

    plt.tight_layout()

    filename = f"trajectory_mjd{int(transition_mjd)}_shift{shift:+d}.pdf"
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight')
    plt.close()


def create_mspe_vs_horizon_plots(results, output_dir):
    """Create MSPE vs prediction horizon plots for each shift."""
    for shift in SHIFTS:
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) == 0:
            continue

        # Aggregate squared errors
        koopman_se_all = np.array([r['koopman_se'] for r in shift_results])
        null_se_all = np.array([r['null_se'] for r in shift_results])
        ar_se_all = np.array([r['ar_se'] for r in shift_results])

        # Mean squared prediction error
        mspe_koopman = np.nanmean(koopman_se_all, axis=0)
        mspe_null = np.nanmean(null_se_all, axis=0)
        mspe_ar = np.nanmean(ar_se_all, axis=0)

        # Standard error for confidence bands
        std_koopman = np.nanstd(koopman_se_all, axis=0) / np.sqrt(np.sum(~np.isnan(koopman_se_all), axis=0))
        std_null = np.nanstd(null_se_all, axis=0) / np.sqrt(np.sum(~np.isnan(null_se_all), axis=0))
        std_ar = np.nanstd(ar_se_all, axis=0) / np.sqrt(np.sum(~np.isnan(ar_se_all), axis=0))

        horizons = np.arange(1, FORWARD_STEPS + 1)
        days = horizons * BIN_SIZE

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(days, mspe_koopman, 'r-', linewidth=2, label='Koopman')
        ax.fill_between(days, mspe_koopman - std_koopman, mspe_koopman + std_koopman,
                       color='red', alpha=0.2)

        ax.plot(days, mspe_null, 'k--', linewidth=2, label='Persistence')
        ax.fill_between(days, mspe_null - std_null, mspe_null + std_null,
                       color='gray', alpha=0.2)

        ax.plot(days, mspe_ar, 'b-', linewidth=2, label=f'AR({AR_ORDER})')
        ax.fill_between(days, mspe_ar - std_ar, mspe_ar + std_ar,
                       color='blue', alpha=0.2)

        ax.set_xlabel("Prediction Horizon (days)", fontsize=12)
        ax.set_ylabel("Mean Squared Prediction Error", fontsize=12)
        ax.legend(loc='best', fontsize=12)
        ax.tick_params(axis='both', labelsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"mspe_vs_horizon_shift{shift:+d}.pdf"),
                   format='pdf', bbox_inches='tight')
        plt.close()


def create_mspe_bar_comparison(results, output_dir):
    """Create grouped bar chart comparing MSPE for Koopman vs baselines at each shift."""
    mspe_koopman_list = []
    mspe_null_list = []
    mspe_ar_list = []

    for shift in SHIFTS:
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) == 0:
            mspe_koopman_list.append(np.nan)
            mspe_null_list.append(np.nan)
            mspe_ar_list.append(np.nan)
            continue

        koopman_se_all = np.array([r['koopman_se'] for r in shift_results])
        null_se_all = np.array([r['null_se'] for r in shift_results])
        ar_se_all = np.array([r['ar_se'] for r in shift_results])

        mspe_koopman_list.append(np.nanmean(koopman_se_all))
        mspe_null_list.append(np.nanmean(null_se_all))
        mspe_ar_list.append(np.nanmean(ar_se_all))

    x = np.arange(len(SHIFTS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, mspe_koopman_list, width, label='Koopman', color='red', alpha=0.8)
    ax.bar(x, mspe_ar_list, width, label=f'AR({AR_ORDER})', color='blue', alpha=0.8)
    ax.bar(x + width, mspe_null_list, width, label='Persistence', color='gray', alpha=0.8)

    ax.set_xlabel("Shift (steps from transition)", fontsize=12)
    ax.set_ylabel("Average MSPE", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:+d}" for s in SHIFTS])
    ax.legend(loc='best', fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mspe_bar_comparison.pdf"),
               format='pdf', bbox_inches='tight')
    plt.close()


def create_dm_summary_bar(results, output_dir):
    """Create bar chart with DM statistics and p-value annotations."""
    dm_stats_persist = []
    p_values_persist = []
    dm_stats_ar = []
    p_values_ar = []

    for shift in SHIFTS:
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) < 3:  # Need enough points for DM test
            dm_stats_persist.append(np.nan)
            p_values_persist.append(np.nan)
            dm_stats_ar.append(np.nan)
            p_values_ar.append(np.nan)
            continue

        # Aggregate predictions and ground truth for DM test
        actual = []
        pred_koopman = []
        pred_null = []
        pred_ar = []

        for r in shift_results:
            for h in range(FORWARD_STEPS):
                if (not np.isnan(r['ground_truth'][h]) and
                    not np.isnan(r['koopman_predictions'][h]) and
                    not np.isnan(r['null_predictions'][h]) and
                    not np.isnan(r['ar_predictions'][h])):
                    actual.append(r['ground_truth'][h])
                    pred_koopman.append(r['koopman_predictions'][h])
                    pred_null.append(r['null_predictions'][h])
                    pred_ar.append(r['ar_predictions'][h])

        if len(actual) < 10:
            dm_stats_persist.append(np.nan)
            p_values_persist.append(np.nan)
            dm_stats_ar.append(np.nan)
            p_values_ar.append(np.nan)
            continue

        # DM test: Koopman vs Persistence
        try:
            dm_result = dm_test(actual, pred_koopman, pred_null, h=1, crit="MSE")
            dm_stats_persist.append(dm_result.DM)
            p_values_persist.append(dm_result.p_value)
        except:
            dm_stats_persist.append(np.nan)
            p_values_persist.append(np.nan)

        # DM test: Koopman vs AR
        try:
            dm_result = dm_test(actual, pred_koopman, pred_ar, h=1, crit="MSE")
            dm_stats_ar.append(dm_result.DM)
            p_values_ar.append(dm_result.p_value)
        except:
            dm_stats_ar.append(np.nan)
            p_values_ar.append(np.nan)

    x = np.arange(len(SHIFTS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    # Bars for Koopman vs Persistence
    colors_persist = ['green' if p < 0.05 else 'lightgray' for p in p_values_persist]
    bars1 = ax.bar(x - width/2, dm_stats_persist, width, color=colors_persist, alpha=0.8, label='vs Persistence')

    # Bars for Koopman vs AR
    colors_ar = ['blue' if p < 0.05 else 'lightblue' for p in p_values_ar]
    bars2 = ax.bar(x + width/2, dm_stats_ar, width, color=colors_ar, alpha=0.8, label=f'vs AR({AR_ORDER})')

    # Add p-value annotations for persistence
    for i, (bar, p) in enumerate(zip(bars1, p_values_persist)):
        if not np.isnan(p):
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
            ax.annotate(f'{p:.3f}{sig}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9)

    # Add p-value annotations for AR
    for i, (bar, p) in enumerate(zip(bars2, p_values_ar)):
        if not np.isnan(p):
            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
            ax.annotate(f'{p:.3f}{sig}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9)

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel("Shift (steps from transition)", fontsize=12)
    ax.set_ylabel("DM Statistic (Koopman vs Baseline)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:+d}" for s in SHIFTS])
    ax.legend(loc='best', fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dm_summary_bar.pdf"),
               format='pdf', bbox_inches='tight')
    plt.close()

    return dm_stats_persist, p_values_persist, dm_stats_ar, p_values_ar


def create_dm_pvalue_vs_horizon_plots(results, output_dir):
    """Create DM p-value vs prediction horizon plots for each shift."""
    for shift in SHIFTS:
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) < 3:
            continue

        p_values_persist = []
        p_values_ar = []

        for h in range(FORWARD_STEPS):
            actual = []
            pred_koopman = []
            pred_null = []
            pred_ar = []

            for r in shift_results:
                if (not np.isnan(r['ground_truth'][h]) and
                    not np.isnan(r['koopman_predictions'][h]) and
                    not np.isnan(r['null_predictions'][h]) and
                    not np.isnan(r['ar_predictions'][h])):
                    actual.append(r['ground_truth'][h])
                    pred_koopman.append(r['koopman_predictions'][h])
                    pred_null.append(r['null_predictions'][h])
                    pred_ar.append(r['ar_predictions'][h])

            if len(actual) < 5:
                p_values_persist.append(np.nan)
                p_values_ar.append(np.nan)
                continue

            # Koopman vs Persistence
            try:
                dm_result = dm_test(actual, pred_koopman, pred_null, h=1, crit="MSE")
                p_values_persist.append(dm_result.p_value)
            except:
                p_values_persist.append(np.nan)

            # Koopman vs AR
            try:
                dm_result = dm_test(actual, pred_koopman, pred_ar, h=1, crit="MSE")
                p_values_ar.append(dm_result.p_value)
            except:
                p_values_ar.append(np.nan)

        horizons = np.arange(1, FORWARD_STEPS + 1)
        days = horizons * BIN_SIZE

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(days, p_values_persist, linewidth=2, color='green', label='vs Persistence')
        ax.plot(days, p_values_ar, linewidth=2, color='blue', label=f'vs AR({AR_ORDER})')
        ax.axhline(y=0.05, color='red', linestyle='--', linewidth=1.5, label='p = 0.05')
        ax.axhline(y=0.01, color='orange', linestyle='--', linewidth=1, label='p = 0.01')

        ax.set_xlabel("Prediction Horizon (days)", fontsize=12)
        ax.set_ylabel("DM Test p-value (Koopman vs Baseline)", fontsize=12)
        ax.set_yscale('log')
        ax.legend(loc='best', fontsize=12)
        ax.tick_params(axis='both', labelsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"dm_pvalue_vs_horizon_shift{shift:+d}.pdf"),
                   format='pdf', bbox_inches='tight')
        plt.close()


def create_skill_score_plot(results, output_dir):
    """Create skill score plots: 1 - (MSPE_koopman / MSPE_baseline) vs horizon."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.viridis(np.linspace(0, 1, len(SHIFTS)))

    for shift_idx, shift in enumerate(SHIFTS):
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) == 0:
            continue

        koopman_se_all = np.array([r['koopman_se'] for r in shift_results])
        null_se_all = np.array([r['null_se'] for r in shift_results])
        ar_se_all = np.array([r['ar_se'] for r in shift_results])

        mspe_koopman = np.nanmean(koopman_se_all, axis=0)
        mspe_null = np.nanmean(null_se_all, axis=0)
        mspe_ar = np.nanmean(ar_se_all, axis=0)

        # Skill score: 1 - (MSPE_koopman / MSPE_baseline)
        # Positive = Koopman better, Negative = baseline better
        skill_persist = 1 - (mspe_koopman / mspe_null)
        skill_ar = 1 - (mspe_koopman / mspe_ar)

        horizons = np.arange(1, FORWARD_STEPS + 1)
        days = horizons * BIN_SIZE

        ax1.plot(days, skill_persist, color=colors[shift_idx], linewidth=2,
                label=f"Shift {shift:+d}")
        ax2.plot(days, skill_ar, color=colors[shift_idx], linewidth=2,
                label=f"Shift {shift:+d}")

    # Left plot: vs Persistence
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax1.set_xlabel("Prediction Horizon (days)", fontsize=12)
    ax1.set_ylabel("Skill Score vs Persistence", fontsize=12)
    ax1.set_title("Koopman vs Persistence", fontsize=12)
    ax1.legend(loc='best', fontsize=10)
    ax1.tick_params(axis='both', labelsize=12)
    ax1.grid(True, alpha=0.3)

    # Right plot: vs AR
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax2.set_xlabel("Prediction Horizon (days)", fontsize=12)
    ax2.set_ylabel(f"Skill Score vs AR({AR_ORDER})", fontsize=12)
    ax2.set_title(f"Koopman vs AR({AR_ORDER})", fontsize=12)
    ax2.legend(loc='best', fontsize=10)
    ax2.tick_params(axis='both', labelsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "skill_score_vs_horizon.pdf"),
               format='pdf', bbox_inches='tight')
    plt.close()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("FLUX PREDICTION EVALUATION SCRIPT")
    print("=" * 70)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # -------------------------------------------------------------------------
    # LOAD AND PREPROCESS DATA
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("LOADING AND PREPROCESSING DATA")
    print("-" * 70)

    df = read_time_series_data(DATA_FILE)
    t_origin = df['Time'][:].values.flatten()
    y_origin = df['Flux'][:].values
    dy_origin = df['Flux_Error'][:].values

    print(f"Loaded {len(t_origin)} data points")
    print(f"Time range: {t_origin.min():.1f} - {t_origin.max():.1f} MJD")

    # Standardize
    mean_origin = np.mean(y_origin)
    std_origin = np.std(y_origin - mean_origin)
    y_origin = (y_origin - mean_origin) / std_origin
    dy_origin = dy_origin / std_origin

    # Rebin full dataset
    nbins_full = int((np.max(t_origin) - np.min(t_origin)) / BIN_SIZE)
    t_rebin_full, y_rebin_full, dy_rebin_full = rebin_timeseries(
        t_origin, y_origin, dy_origin, nbins_full
    )

    print(f"Rebinned to {len(t_rebin_full)} bins")

    # -------------------------------------------------------------------------
    # FIT GLOBAL GP
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("FITTING GLOBAL GP")
    print("-" * 70)

    GPR_list, boundary_list = fit_sliding_window_gpr(
        n_samples=N_GP_SAMPLES,
        step_size=STEP_SIZE,
        overlap_factor=OVERLAP_FACTOR,
        t=t_rebin_full,
        y=y_rebin_full,
        dy=dy_rebin_full,
        length_scale=LENGTH_SCALE
    )

    t_min = t_rebin_full.min()
    t_max = t_rebin_full.max()
    nbins_full = int((t_max - t_min) / BIN_SIZE)
    t_axis_full = np.linspace(t_min, t_max, nbins_full)

    Y_mean_full, Y_std_full = compute_mean_prediction(
        GPR_list, boundary_list, t_axis_full,
        l_factor=L_FACTOR
    )

    print(f"GP fitted with {len(GPR_list)} windows")

    # -------------------------------------------------------------------------
    # FIND TRANSITION POINTS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("FINDING TRANSITION POINTS")
    print("-" * 70)

    # Filter to past MJD_THRESHOLD
    mask = t_axis_full > MJD_THRESHOLD
    transition_frame = [54114.48319964, 54280.51918822, 54332.95160566, 54394.12275935, 54518.64975079, 54750.22626118, 54925.000986, 55027.68113683, 55425.2936358, 55656.87014618, 55720.22598393, 55912.47818123, 56117.8384829,  57904.91004419, 57952.97309352, 58199.84239233, 58330.92343595, 58890.20255537, 59226.64390065, 59403, 59429.81951826, 59886.41848685, 60203.19767559, 60607.36422674]

    print(f"Found {len(transition_frame)} transition points past MJD {MJD_THRESHOLD}")
    print(f"Transition MJDs: {[int(t) for t in transition_frame]}")

    # -------------------------------------------------------------------------
    # TRAIN GLOBAL INVERSE MODEL
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("TRAINING GLOBAL INVERSE MODEL")
    print("-" * 70)

    # Use GP-smoothed data for global inverse model training
    # This is faster (fewer points) and more consistent with prediction loop
    P_data = Y_mean_full[:-LAG_TIME]
    P_error = Y_std_full[:-LAG_TIME]
    P_time = t_axis_full[:-LAG_TIME]

    F_data = Y_mean_full[LAG_TIME:]
    F_error = Y_std_full[LAG_TIME:]
    F_time = t_axis_full[LAG_TIME:]

    print(f"Training on GP-smoothed data: {len(P_data)} samples")

    # Build Hankel matrices using the local 3-output version
    H_P_global, H_P_error_global, H_Tp_global = build_hankel_matrix(P_time, P_data, P_error, WINDOW_SIZE)
    H_F_global, H_F_error_global, H_Tf_global = build_hankel_matrix(F_time, F_data, F_error, WINDOW_SIZE)

    # Dictionary
    X_dict = ConcatDictionary([FourierDictionary(n_frequencies=2), PolynomialDictionary(degree=1)])

    # EDMD
    psi_P_train = X_dict(H_P_global)

    K_eigvals, K_eigvecs, K, G = edmd_wls(
        H_P_global, H_F_global,
        H_P_error_global, H_F_error_global,
        dictionary=X_dict,
        rank_cut=0
    )

    print(f"K matrix shape: {K.shape}")

    # Train inverse model
    n_features = K_eigvecs.shape[0]
    inverse_model = TimeSeriesNet(
        input_dim=n_features,
        hidden_dim=3*n_features,
        output_dim=WINDOW_SIZE
    )

    n_samples = psi_P_train.shape[0]
    torch_psi_X = torch.tensor(psi_P_train, dtype=torch.float32)
    torch_X = torch.tensor(H_P_global, dtype=torch.float32)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(inverse_model.parameters(), lr=LR)

    print(f"Training inverse model for {N_EPOCHS} epochs...")
    for epoch in range(N_EPOCHS):
        optimizer.zero_grad()
        y_pred = inverse_model(torch_psi_X)
        loss = criterion(y_pred.squeeze(), torch_X)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % (N_EPOCHS // 10) == 0:
            print(f"  Epoch {epoch+1}/{N_EPOCHS}, Loss = {loss.item():.6f}")

    inverse_model.eval()
    inverse_model_state = inverse_model.state_dict()

    # -------------------------------------------------------------------------
    # BUILD TASK LIST
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("BUILDING TASK LIST")
    print("-" * 70)

    tasks = []
    for trans_idx, transition_mjd in enumerate(transition_frame):
        for shift_idx, shift in enumerate(SHIFTS):
            tasks.append((transition_mjd, shift, trans_idx, shift_idx))

    total = len(tasks)
    print(f"Total tasks: {total} ({len(transition_frame)} transitions x {len(SHIFTS)} shifts)")

    # -------------------------------------------------------------------------
    # PARALLEL EVALUATION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("RUNNING PARALLEL EVALUATION")
    print("-" * 70)

    # Prepare shared data
    shared_dict = {
        't_origin': t_origin,
        'y_origin': y_origin,
        'dy_origin': dy_origin,
        't_axis_full': t_axis_full,
        'Y_mean_full': Y_mean_full,
        'inverse_model_state': inverse_model_state,
        'X_dict': X_dict,
    }

    results = []
    start_total = time.time()

    if N_WORKERS == 1:
        # Single worker mode
        _SHARED_DATA.update(shared_dict)

        for i, task in enumerate(tasks):
            result = evaluate_single_point(task)
            results.append(result)
            # Create trajectory plot immediately
            if result['success']:
                create_trajectory_plot(result, OUTPUT_DIR)
            pct = 100 * (i + 1) / total
            status = "OK" if result['success'] else "FAIL"
            elapsed = time.time() - start_total
            print(f"[{i+1:3d}/{total}] {pct:5.1f}% | Trans {result['trans_idx']+1:2d} Shift {result['shift']:+d} | "
                  f"{status} | {elapsed/60:.1f}m elapsed", flush=True)
    else:
        # Multi-process mode
        with Pool(N_WORKERS, initializer=_init_worker, initargs=(shared_dict,)) as pool:
            for i, result in enumerate(pool.imap_unordered(evaluate_single_point, tasks, chunksize=1)):
                results.append(result)
                # Create trajectory plot immediately
                if result['success']:
                    create_trajectory_plot(result, OUTPUT_DIR)
                pct = 100 * (i + 1) / total
                status = "OK" if result['success'] else "FAIL"
                elapsed = time.time() - start_total
                print(f"[{i+1:3d}/{total}] {pct:5.1f}% | Trans {result['trans_idx']+1:2d} Shift {result['shift']:+d} | "
                      f"{status} | {elapsed/60:.1f}m elapsed", flush=True)

    elapsed_total = time.time() - start_total
    print(f"\nTotal time: {elapsed_total/60:.1f} minutes")

    n_success = sum(1 for r in results if r['success'])
    print(f"Successful evaluations: {n_success}/{total}")

    # -------------------------------------------------------------------------
    # GENERATE PLOTS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("GENERATING PLOTS")
    print("-" * 70)

    # Trajectory plots already created during evaluation
    print(f"Trajectory plots: {sum(1 for r in results if r['success'])} already saved during evaluation")

    # MSPE vs horizon plots
    print("Creating MSPE vs horizon plots...")
    create_mspe_vs_horizon_plots(results, OUTPUT_DIR)
    print(f"  Saved {len(SHIFTS)} MSPE vs horizon plots")

    # MSPE bar comparison
    print("Creating MSPE bar comparison...")
    create_mspe_bar_comparison(results, OUTPUT_DIR)
    print("  Saved mspe_bar_comparison.pdf")

    # DM summary bar
    print("Creating DM summary bar...")
    dm_stats_persist, p_values_persist, dm_stats_ar, p_values_ar = create_dm_summary_bar(results, OUTPUT_DIR)
    print("  Saved dm_summary_bar.pdf")

    # DM p-value vs horizon plots
    print("Creating DM p-value vs horizon plots...")
    create_dm_pvalue_vs_horizon_plots(results, OUTPUT_DIR)
    print(f"  Saved {len(SHIFTS)} DM p-value vs horizon plots")

    # Skill score plot
    print("Creating skill score plot...")
    create_skill_score_plot(results, OUTPUT_DIR)
    print("  Saved skill_score_vs_horizon.pdf")

    # -------------------------------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("SAVING RESULTS")
    print("-" * 70)

    # Save results dictionary as .npy
    results_dict = {
        'results': results,
        'shifts': SHIFTS,
        'forward_steps': FORWARD_STEPS,
        'transition_mjds': transition_frame,
        'dm_stats_persist': dm_stats_persist,
        'dm_pvalues_persist': p_values_persist,
        'dm_stats_ar': dm_stats_ar,
        'dm_pvalues_ar': p_values_ar,
        'hyperparameters': {
            'bin_size': BIN_SIZE,
            'window_size': WINDOW_SIZE,
            'n_gp_samples': N_GP_SAMPLES,
            'step_size': STEP_SIZE,
            'overlap_factor': OVERLAP_FACTOR,
            'length_scale': LENGTH_SCALE,
            'l_factor': L_FACTOR,
            'sigma_threshold': SIGMA_THRESHOLD,
            'n_samplers': N_SAMPLERS,
            'n_epochs': N_EPOCHS,
            'ar_order': AR_ORDER,
        }
    }
    np.save(os.path.join(OUTPUT_DIR, "evaluation_results.npy"), results_dict, allow_pickle=True)
    print("  Saved evaluation_results.npy")

    # Save summary CSV
    summary_rows = []
    for shift_idx, shift in enumerate(SHIFTS):
        shift_results = [r for r in results if r['shift'] == shift and r['success']]

        if len(shift_results) > 0:
            koopman_se_all = np.array([r['koopman_se'] for r in shift_results])
            null_se_all = np.array([r['null_se'] for r in shift_results])
            ar_se_all = np.array([r['ar_se'] for r in shift_results])
            avg_mspe_koopman = np.nanmean(koopman_se_all)
            avg_mspe_null = np.nanmean(null_se_all)
            avg_mspe_ar = np.nanmean(ar_se_all)
        else:
            avg_mspe_koopman = np.nan
            avg_mspe_null = np.nan
            avg_mspe_ar = np.nan

        summary_rows.append({
            'shift': shift,
            'avg_mspe_koopman': avg_mspe_koopman,
            'avg_mspe_persist': avg_mspe_null,
            'avg_mspe_ar': avg_mspe_ar,
            'dm_stat_vs_persist': dm_stats_persist[shift_idx] if shift_idx < len(dm_stats_persist) else np.nan,
            'dm_pval_vs_persist': p_values_persist[shift_idx] if shift_idx < len(p_values_persist) else np.nan,
            'dm_stat_vs_ar': dm_stats_ar[shift_idx] if shift_idx < len(dm_stats_ar) else np.nan,
            'dm_pval_vs_ar': p_values_ar[shift_idx] if shift_idx < len(p_values_ar) else np.nan,
            'n_successful': len(shift_results),
        })

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(OUTPUT_DIR, "evaluation_summary.csv"),
        index=False
    )
    print("  Saved evaluation_summary.csv")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
