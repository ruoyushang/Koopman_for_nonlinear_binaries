import numpy as np
import pandas as pd

# Helper to compute derivatives using backward finite difference
def estimate_derivative_backward_finite_difference(X_segment, dt):
    """
    Estimates the derivative of a time series using backward finite difference.

    Args:
        X_segment (np.ndarray): A 1D or 2D NumPy array of the time series data.
                                If 2D, shape should be (m, n) where m is the
                                number of data points and n is the number of variables.
        dt (float): The time step between data points.

    Returns:
        np.ndarray: A NumPy array of the estimated derivatives, with the same
                    shape as X_segment.
    """
    if X_segment.ndim == 1:
        X_segment = X_segment.reshape(-1, 1)

    m, n = X_segment.shape
    Xdot_est = np.zeros_like(X_segment)

    # Backward finite difference: (X[i] - X[i-1]) / dt
    # The first point's derivative is approximated using the first two points
    if m > 1:
        Xdot_est[1:, :] = (X_segment[1:, :] - X_segment[:-1, :]) / dt
        # Approximate the derivative at the first point using the same method as the second point
        Xdot_est[0, :] = Xdot_est[1, :] # Or could use forward difference if desired

    return Xdot_est

def ROC_curve(true_indicator, pred_indicator, n_intervals=20):

    true_positive = np.array([0. for i in range(n_intervals)])
    false_positive = np.array([0. for i in range(n_intervals)])
    true_negative = np.array([0. for i in range(n_intervals)])
    false_negative = np.array([0. for i in range(n_intervals)])

    for i in range(n_intervals):
        threshold = 0. + float(i+1)/float(n_intervals)
        for t in range(0,len(true_indicator)):
            if true_indicator[t]==1.:
                if pred_indicator[t]>threshold:
                    true_positive[i] += 1.
                else:
                    false_negative[i] += 1.
            else:
                if pred_indicator[t]>threshold:
                    false_positive[i] += 1.
                else:
                    true_negative[i] += 1.

    # true positive rate
    TPR = true_positive / (true_positive+false_negative)

    # false positive rate
    FPR = false_positive / (false_positive+true_negative)

    return TPR, FPR

def transition_forecast_function(X, threshold=0., interval=20.):
    """
    indicator function of state transition.

    Args:
        X (np.narray): A 1D NumPy array of the time series data.
        threshold (float): Threshold for transitions.

    Returns:
        np.narray: A 1D NumPy array of the indicator.
    """

    n_frames = len(X)
    pitch_frame = []
    transition_frame = []
    transition_sign = []

    Xdot = estimate_derivative_backward_finite_difference(X, 1.0)

    for t in range(1,n_frames):
        y = (X[t]-threshold) * (X[t-1]-threshold)
        z = X[t]-X[t-1]
        if y<0.:
            transition_frame += [t]
            if z>0.:
                transition_sign += [1.]
            else:
                transition_sign += [-1.]
        if Xdot[t] * Xdot[t-1]<0.:
            pitch_frame += [t]

    P = np.zeros_like(X)
    for t in range(0,n_frames):
        min_nsteps = interval
        for f in range(0,len(transition_frame)):
            if transition_sign[f]<0.:
                continue
            if (transition_frame[f]-t)<0.: 
                continue
            inv_nsteps = 1. / float((transition_frame[f]-t)+1)
            nsteps = float(transition_frame[f]-t)
            if nsteps < min_nsteps:
                min_nsteps = nsteps
        P[t] = - (min_nsteps - interval) / interval

    return P

def transition_indicator_function(X, threshold=0., interval=5.):
    """
    indicator function of state transition.

    Args:
        X (np.narray): A 1D NumPy array of the time series data.
        threshold (float): Threshold for transitions.

    Returns:
        np.narray: A 1D NumPy array of the indicator.
    """

    n_frames = len(X)
    pitch_frame = []
    transition_frame = []
    transition_sign = []

    Xdot = estimate_derivative_backward_finite_difference(X, 1.0)

    for t in range(1,n_frames):
        y = (X[t]-threshold) * (X[t-1]-threshold)
        z = X[t]-X[t-1]
        if y<0.:
            transition_frame += [t]
            if z>0.:
                transition_sign += [1.]
            else:
                transition_sign += [-1.]
        if Xdot[t] * Xdot[t-1]<0.:
            pitch_frame += [t]

    P = np.zeros(len(X)-interval)
    for t in range(0,len(X)-interval):
        for f in range(0,len(transition_frame)):
            if (transition_frame[f]-t)<interval and (transition_frame[f]-t)>0.:
                P[t] = 1.0

    return P

def read_time_series_data(filepath: str):
    """
    Reads time-series data (Time, Flux, Flux Error) from a file and plots
    the Flux vs. Time, using the Flux Error for vertical error bars.

    The file is assumed to be comma-separated with quoted values and no header.

    Args:
        filepath (str): The path to the data file (e.g., 'rxte_4u1705.txt').
    """
    print(f"Attempting to read data from: {filepath}")

    try:
        # Load the data using pandas.
        # We assume the data is comma-separated (sep=',') and has no header (header=None).
        # We assign explicit names to the three columns for clarity.
        df = pd.read_csv(
            filepath,
            sep=',',
            header=None,
            names=['Time', 'Flux', 'Flux_Error'],
            # Pandas is usually smart enough to handle quoted scientific notation,
            # but we explicitly convert types just in case.
        )

        # Convert columns to numeric, using 'coerce' to turn any non-numeric
        # value (like leftover quotes or labels) into NaN, which we drop next.
        df['Time'] = pd.to_numeric(df['Time'], errors='coerce')
        df['Flux'] = pd.to_numeric(df['Flux'], errors='coerce')
        df['Flux_Error'] = pd.to_numeric(df['Flux_Error'], errors='coerce')

        # Drop rows where the conversion failed
        df.dropna(inplace=True)

        if df.empty:
            print("Error: After cleaning, no valid data points remain for plotting.")
            return

        print(f"Successfully loaded {len(df)} valid data points.")

        return df

    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found. Please ensure it is in the correct directory.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def rebin_timeseries(t, y, dy, nbins):
    """
    Rebin unevenly spaced time series to uniform grid with inverse variance weighting. 
    Then standardizes flux (mean=0, std=1) and errors by the same factor. 

    Assumes Gaussian errors. Assumes all data points in a bin are independent estimates of a true underlying flux. 
    
    Parameters
    ----------
    t: Time values
    y: Flux values
    dy: Flux uncertainties
    nbins: Number of uniform bins
        
    Returns
    -------
    t_out: Rebinned time values
    y_out: Rebinned flux (standardized)
    dy_out: Rebinned uncertainties (standardized)
    """
    # Create uniform grid
    t_grid = np.linspace(t.min(), t.max(), nbins)
    
    # Assign each point to a bin with inverse variance weighting
    bin_idx = np.digitize(t, t_grid) - 1
    weights = 1 / dy**2
    
    # Filter valid bins
    valid = (bin_idx >= 0) & (bin_idx < nbins - 1)
    bin_idx = bin_idx[valid]
    weights = weights[valid]
    
    # Compute weighted sums for each bin
    n_bins = nbins - 1
    w_sum = np.bincount(bin_idx, weights=weights, minlength=n_bins)
    t_sum = np.bincount(bin_idx, weights=t[valid] * weights, minlength=n_bins)
    y_sum = np.bincount(bin_idx, weights=y[valid] * weights, minlength=n_bins)
    
    # Calculate weighted averages for bins containing data
    has_data = w_sum > 0
    #t_out = t_sum[has_data] / w_sum[has_data]
    t_out = t_grid[:-1][has_data] # enforcing uniform spacing
    y_out = y_sum[has_data] / w_sum[has_data]
    dy_out = 1 / np.sqrt(w_sum[has_data])
    
    # Standardize flux to zero mean and unit variance
    y_mean = np.mean(y_out)
    y_std = np.std(y_out)
    y_out = (y_out - y_mean) / y_std
    dy_out = dy_out / y_std
    
    return t_out, y_out, dy_out

def bin_to_common_grid(df, time_col, flux_col, error_col, bin_edges, bin_centers):
    df['bin_index'] = np.digitize(df[time_col], bin_edges) - 1
    
    binned_data = []
    for i, bin_center in enumerate(bin_centers):
        bin_data = df[df['bin_index'] == i]
        
        if len(bin_data) > 0:
            weights = 1 / (bin_data[error_col]**2) # Inverse variance weight
            weighted_flux = np.sum(bin_data[flux_col] * weights) / np.sum(weights) # Weighted mean for countrate
            weighted_error = 1 / np.sqrt(np.sum(weights)) # Weighted sD for countrate
            
            binned_data.append({
                'Time': bin_center,
                'Flux': weighted_flux,
                'Flux_Error': weighted_error,
            })
        else:
            # Empty bin - fill with NaN: every bin for both LCs should have a "value"
            binned_data.append({
                'Time': bin_center,
                'Flux': np.nan,
                'Flux_Error': np.nan,
            })
    
    return pd.DataFrame(binned_data)

def future_flux_function(X, interval=20.):
    """
    indicator function of state transition.

    Args:
        X (np.narray): A 1D NumPy array of the time series data.

    Returns:
        np.narray: A 1D NumPy array of the indicator.
    """

    n_frames = len(X)
    P = np.zeros((n_frames-interval,interval))
    for s in range(0,interval):
        for t in range(0,n_frames-interval):
            P[t,s] = X[t+s+1]

    return P

