import numpy as np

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
