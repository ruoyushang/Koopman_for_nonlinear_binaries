import numpy as np

def build_hankel_matrix(data, window_size):
    """
    Builds a Hankel matrix from a 1D time series data.

    Args:
        data (np.ndarray): 1D time series data.
        window_size (int): The size of the window for each row of the Hankel matrix.

    Returns:
        np.ndarray: The Hankel matrix.
    """
    n_samples = len(data)
    hankel_matrix = np.zeros((n_samples - window_size + 1, window_size))
    for i in range(n_samples - window_size + 1):
        hankel_matrix[i, :] = data[i : i + window_size]
    return hankel_matrix
