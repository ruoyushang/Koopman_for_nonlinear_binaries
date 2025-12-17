import numpy as np
from scipy.interpolate import interp1d

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

def fit_sliding_window_gpr(t, y, dy, n_samples=5, step_size=120, overlap_factor=5, length_scale=10):
    """
    Fit Gaussian Process Regressors using a sliding window approach with overlap.
    
    Parameters
    ----------
    t : array-like, shape (n,)
        Time values
    y : array-like, shape (n,)
        Flux values (standardized)
    dy : array-like, shape (n,)
        Flux uncertainties (standardized)
    n_samples : int
        Number of random restarts for the optimizer
    step_size : int
        Number of data points to advance for each window
    overlap_factor : int
        Number of GPs overlapping at each point
    length_scale : float
        length scale for the RBF kernel (10 optimal for 4u1705)
        Control the smoothness of
    
    Returns
    -------
    GPR_list : list
        List of fitted GaussianProcessRegressor objects
    boundary_list : list
        List of [t_min, t_max] boundaries for each window
    """
    GPR_list = []
    boundary_list = []
    
    n_steps = len(t) // step_size
    min_length_scale = 0.2*length_scale
    max_length_scale = 5.0*length_scale
    
    for i in range(n_steps):
        start_idx = i * step_size
        end_idx = start_idx + int(overlap_factor * step_size)
        
        local_t = t[start_idx:end_idx].reshape(-1, 1)
        local_y = y[start_idx:end_idx].reshape(-1, 1)
        local_dy = dy[start_idx:end_idx]
        
        boundary_list += [[local_t[0], local_t[-1]]]
        
        # Define kernel: RBF + noise term
        kernel = 1.0 * RBF(length_scale=length_scale, 
                           length_scale_bounds=(min_length_scale, max_length_scale)) + \
               WhiteKernel(noise_level=local_dy.mean()**2, 
                           noise_level_bounds=(1e-20, 100))
        gpr = GaussianProcessRegressor(kernel=kernel, 
                                       alpha=local_dy**2, 
                                       n_restarts_optimizer=n_samples)
        gpr.fit(local_t, local_y)

        GPR_list.append(gpr)
    
    return GPR_list, boundary_list

def fit_forwarding_gpr(t, y, dy, n_samples=5, window_size=300, min_length_scale=10):
    """
    Fit Gaussian Process Regressors using only past data.
    
    Parameters
    ----------
    t : array-like, shape (n,)
        Time values
    y : array-like, shape (n,)
        Flux values (standardized)
    dy : array-like, shape (n,)
        Flux uncertainties (standardized)
    n_samples : int
        Number of random restarts for the optimizer
    window_size : int
        Number of data points for each window
    min_length_scale : float
        Minimum length scale for the RBF kernel (10 optimal for 4u1705)
        Control the smoothness of
    
    Returns
    -------
    t_out : array-like, shape (n,)
        Time values
    y_out : array-like, shape (n,)
        Flux values (standardized)
    dy_out : array-like, shape (n,)
        Flux uncertainties (standardized)
    """
    t_out = []
    y_out = []
    dy_out = []
    
    for i in range(0, len(t)-window_size):
        #print (f"processing {i}/{len(t)-window_size}")
        start_idx = i
        end_idx = start_idx + window_size
        
        local_t = t[start_idx:end_idx].reshape(-1, 1)
        local_y = y[start_idx:end_idx].reshape(-1, 1)
        local_dy = dy[start_idx:end_idx]
        
        # Define kernel: RBF + noise term
        kernel = 1.0 * RBF(length_scale=100.0, 
                           length_scale_bounds=(min_length_scale, 10000)) + \
               WhiteKernel(noise_level=local_dy.mean()**2, 
                           noise_level_bounds=(1e-20, 100))
        gpr = GaussianProcessRegressor(kernel=kernel, 
                                       alpha=local_dy**2, 
                                       n_restarts_optimizer=n_samples)
        gpr.fit(local_t, local_y)

        gpr_y_mean, gpr_y_std = gpr.predict(local_t, return_std=True)

        if i==0:
            for j in range(len(local_t)):
                t_out.append(local_t[j])
                y_out.append(gpr_y_mean[j])
                dy_out.append(gpr_y_std[j])
        else:
            t_out.append(local_t[-1])
            y_out.append(gpr_y_mean[-1])
            dy_out.append(gpr_y_std[-1])
    
    t_out = np.array(t_out)
    y_out = np.array(y_out)
    dy_out = np.array(dy_out)

    return t_out, y_out, dy_out

def compute_window_weights(t_axis, std_pred, boundary, l_factor=0.2):
    """
    Compute Gaussian+inverse-variance weights for a single GP window.
    Helper for compute_mean_prediction
    """
    t_min, t_max = boundary
    center = (t_min + t_max) / 2
    l = l_factor * (t_max - t_min)
    
    # Mask for valid region
    in_bounds = (t_axis >= t_min) & (t_axis <= t_max)
    
    # Weight = (1/variance) * light-tailed decay function (gaussian)
    inv_var = 1.0 / (std_pred**2+1e-10)
    gaussian = np.exp(-0.5 * (t_axis - center)**2 / l**2)
    
    return in_bounds * inv_var * gaussian

def compute_mean_prediction(GPR_list, boundary_list, t_axis, l_factor=0.15):
    """
    Combine predictions from multiple overlapping GPs using weighted averaging.
    
    Parameters
    ----------
    GPR_list : list of GaussianProcessRegressor (Fitted GP models)
    boundary_list : list of [t_min, t_max]
        Valid boundaries for each GP
    t_axis : Time axis for predictions (shape (n,))
    l_factor : Lengthscale factor: Controls Gaussian weight decay
    
    Returns
    -------
    mean : Combined mean prediction (shape (n,))
    std : Combined uncertainty (shape (n,))
    """
    n_windows = len(GPR_list)
    n_times = len(t_axis)
    
    # Get predictions from all GPs
    preds = np.zeros((n_windows, n_times))
    std_preds = np.zeros((n_windows, n_times))
    
    X = t_axis.reshape(-1, 1)
    for i, gpr in enumerate(GPR_list):
        y_mean, y_std = gpr.predict(X, return_std=True)
        preds[i, :] = y_mean.flatten()
        std_preds[i, :] = y_std.flatten()
    
    # Compute weights for each window
    weights = np.zeros((n_windows, n_times))
    for i in range(n_windows):
        weights[i, :] = compute_window_weights(
            t_axis, std_preds[i, :], boundary_list[i], 
            l_factor
        )
    
    # Combine: weighted average of means and stds
    weight_sum = weights.sum(axis=0)
    valid = weight_sum > 0
    
    mean = np.full(n_times, np.nan)
    std = np.full(n_times, np.nan)
    
    mean[valid] = (weights[:, valid].T @ preds[:, valid]).diagonal() / weight_sum[valid]
    std[valid] = (weights[:, valid].T @ std_preds[:, valid]).diagonal() / weight_sum[valid]
    
    return mean, std

def print_gaussian_tail_weight(l_factor=0.2):
    """Print Gaussian weight at window boundary relative to center."""
    # At center: gauss = 1.0
    # At boundary: distance = 0.5 * window_width, l = l_factor * window_width
    # So: gauss_tail = exp(-0.5 * (0.5 / l_factor)^2)
    gauss_tail = np.exp(-0.125 / l_factor**2)
    frac_diff = 1.0 - gauss_tail
    
    print(f"l_factor = {l_factor}:")
    print(f"  Gaussian weight at center: 1.000")
    print(f"  Gaussian weight at boundary: {gauss_tail:.4f}")
    print(f"  Fractional difference: {frac_diff:.4f} ({100*frac_diff:.1f}%)")

def detect_outliers(t, y, dy, t_gp, y_gp, sigma_thresh=4.0):
    """
    Detect outliers based on standardized residuals from GP predictions.
    
    Args:
        t: Time array of observations
        y: Flux values
        dy: Flux uncertainties
        t_gp: Time array of GP predictions 
        y_gp: GP mean predictions
        sigma_thresh: Threshold in standard deviations for outlier detection
    
    Returns:
        inliers: Boolean mask for inlier points
        outliers: Boolean mask for outlier points
        std_resid: Standardized residuals
    """
    # Interpolate GP predictions to observation times
    y_gp_interp = interp1d(t_gp, y_gp, kind='linear', bounds_error=False, fill_value=np.nan)(t)
    
    # Calculate standardized residuals
    resid = y - y_gp_interp
    std_resid = (resid - np.nanmean(resid)) / np.nanstd(resid)
    
    # Create masks
    inliers = np.abs(std_resid) <= sigma_thresh
    outliers = ~inliers
    
    return inliers, outliers, std_resid
