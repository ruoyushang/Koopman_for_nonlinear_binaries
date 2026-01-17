"""
Prediction methods for Koopman-based flux forecasting.

Contains:
- 2 reconstruction functions (NN-based, Koopman modes)
- 3 prediction functions (eigenfunction direct, iterative K, hybrid)
- Training utilities
"""

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, '../')

from koopman_tools.torch_utils import TimeSeriesNet
from koopman_tools.dict_utils import ConcatDictionary, FourierDictionary, PolynomialDictionary, IdentityDictionary


# =============================================================================
# Utility Functions
# =============================================================================

def local_maxima_indices(x):
    """Find indices of local maxima in array x."""
    x = np.asarray(x)
    return np.where((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]))[0] + 1


def find_transition_time_points(flux, time, min_time=None):
    """
    Find transition time points by detecting local maxima of local variance.

    High local variance indicates state transitions or dynamic regime changes.

    Args:
        flux: Flux values (GP smoothed or raw)
        time: Corresponding time values
        min_time: Optional minimum time to consider (filter out early data)

    Returns:
        transition_times: List of transition times, sorted by variance (highest first)
    """
    if min_time is not None:
        mask = time > min_time
        flux = flux[mask]
        time = time[mask]

    # Compute local variance in sliding window of ±5 points
    fvar = np.zeros_like(flux)
    for i in range(len(flux)):
        window_start = max(0, i - 5)
        window_end = min(i + 5, len(flux))
        window = flux[window_start:window_end]
        fvar[i] = np.var(window - np.mean(window))

    # Find local maxima of variance
    maxima_idx = local_maxima_indices(fvar)

    # Sort by variance magnitude (descending)
    sorted_idx = maxima_idx[np.argsort(fvar[maxima_idx])[::-1]]

    # Return times of transition points
    return [time[i] for i in sorted_idx]


def get_state_indices(dictionary, window_size):
    """
    Get indices of state variables (identity observable) in dictionary output.

    Supports:
    - IdentityDictionary: Returns all indices [0, 1, ..., window_size-1]
    - PolynomialDictionary(degree>=1): Returns linear term indices (after constant)
    - ConcatDictionary: Finds IdentityDictionary or PolynomialDictionary within

    Args:
        dictionary: The observable dictionary (ConcatDictionary, IdentityDictionary, or PolynomialDictionary)
        window_size: Size of input Hankel rows

    Returns:
        state_indices: List of indices corresponding to raw state variables
    """
    test_input = np.zeros((1, window_size))

    if isinstance(dictionary, IdentityDictionary):
        # Identity returns input unchanged: all indices are state
        return list(range(window_size))

    elif isinstance(dictionary, PolynomialDictionary):
        if dictionary.degree >= 1:
            # Polynomial features: [1, x0, x1, ..., x_{w-1}, x0^2, ...]
            # Linear terms are at indices 1 to 1+window_size (after constant)
            return list(range(1, 1 + window_size))
        else:
            raise ValueError("PolynomialDictionary must have degree >= 1")

    elif isinstance(dictionary, ConcatDictionary):
        # Search for IdentityDictionary first, then PolynomialDictionary
        offset = 0
        for d in dictionary.dicts:
            test_out = d(test_input)
            n_out = test_out.shape[1]

            if isinstance(d, IdentityDictionary):
                # Identity: all outputs are state
                return list(range(offset, offset + window_size))

            elif isinstance(d, PolynomialDictionary) and d.degree >= 1:
                # Linear terms after constant
                linear_start = offset + 1
                linear_end = linear_start + window_size
                return list(range(linear_start, linear_end))

            offset += n_out

        raise ValueError("No IdentityDictionary or PolynomialDictionary(degree>=1) found in ConcatDictionary")

    else:
        raise ValueError(f"Cannot extract state indices from dictionary type: {type(dictionary)}")


# =============================================================================
# Reconstruction Functions
# =============================================================================

def reconstruct_nn(psi_future, inverse_model):
    """
    Reconstruction Method 1: Use trained NN to map from dictionary space to state space.

    Args:
        psi_future: Lifted observables after K forwarding, shape (n_samples, n_obs)
        inverse_model: Trained TimeSeriesNet that maps psi -> Hankel row

    Returns:
        H_reconstructed: Reconstructed Hankel rows, shape (n_samples, window_size)
    """
    # Convert to torch tensor if needed
    if isinstance(psi_future, np.ndarray):
        psi_tensor = torch.tensor(psi_future.real, dtype=torch.float32)
    else:
        psi_tensor = psi_future

    # Run through inverse model
    with torch.no_grad():
        H_reconstructed = inverse_model(psi_tensor).numpy()

    return H_reconstructed


def reconstruct_linear_term(psi_future, state_indices):
    """
    Use Koopman modes (eigenvector matrix) for direct reconstruction.

    Extracts the state directly from the observable vector by indexing the polynomial
    degree-1 terms (identity observable).

    Args:
        psi_future: Lifted observables after evolution, shape (n_samples, n_obs)
        state_indices: Indices in psi corresponding to identity observable (from PolynomialDictionary)

    Returns:
        H_reconstructed: Reconstructed state, shape (n_samples, len(state_indices))
    """
    # Direct extraction from polynomial degree-1 terms
    # These are the identity observables: psi[state_indices] = [x0, x1, ..., x_{w-1}]
    H_reconstructed = psi_future[:, state_indices].real

    return H_reconstructed


# =============================================================================
# Training Functions
# =============================================================================

def train_inverse_model(psi_train, H_train, n_epochs=5000, lr=1e-4, hidden_factor=3, verbose=True):
    """
    Train NN inverse model for reconstruct_nn.

    Learns the mapping: psi (lifted observables) -> H (Hankel rows / state)

    Args:
        psi_train: Lifted training data, shape (n_samples, n_obs)
        H_train: Target Hankel rows, shape (n_samples, window_size)
        n_epochs: Number of training epochs
        lr: Learning rate
        hidden_factor: Hidden layer size multiplier (hidden_dim = hidden_factor * input_dim)
        verbose: Whether to print training progress

    Returns:
        inverse_model: Trained TimeSeriesNet
    """
    n_obs = psi_train.shape[1]
    window_size = H_train.shape[1]

    # Create model
    inverse_model = TimeSeriesNet(
        input_dim=n_obs,
        hidden_dim=hidden_factor * n_obs,
        output_dim=window_size
    )

    # Convert to tensors
    X = torch.tensor(psi_train.real, dtype=torch.float32)
    Y = torch.tensor(H_train, dtype=torch.float32)

    # Training
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(inverse_model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        y_pred = inverse_model(X)
        loss = criterion(y_pred, Y)
        loss.backward()
        optimizer.step()

        if verbose and (epoch + 1) % (n_epochs // 10) == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}, Loss = {loss.item():.6f}")

    inverse_model.eval()
    return inverse_model


def train_flux_model(eigenfunctions_train, flux_targets, n_steps, n_epochs=5000, lr=1e-4, hidden_factor=3, verbose=True):
    """
    Train NN flux model for predict_eigenfunction_direct.

    Learns the mapping: eigenfunctions -> future flux trajectory

    Args:
        eigenfunctions_train: Eigenfunction projections, shape (n_samples, n_obs)
        flux_targets: Future flux values, shape (n_samples, n_steps)
        n_steps: Prediction horizon (output_dim of NN)
        n_epochs: Number of training epochs
        lr: Learning rate
        hidden_factor: Hidden layer size multiplier
        verbose: Whether to print training progress

    Returns:
        flux_model: Trained TimeSeriesNet
    """
    n_obs = eigenfunctions_train.shape[1]

    # Create model
    flux_model = TimeSeriesNet(
        input_dim=n_obs,
        hidden_dim=hidden_factor * n_obs,
        output_dim=n_steps
    )

    # Convert to tensors
    X = torch.tensor(eigenfunctions_train, dtype=torch.float32)
    Y = torch.tensor(flux_targets, dtype=torch.float32)

    # Training
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(flux_model.parameters(), lr=lr)

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        y_pred = flux_model(X)
        loss = criterion(y_pred, Y)
        loss.backward()
        optimizer.step()

        if verbose and (epoch + 1) % (n_epochs // 10) == 0:
            print(f"Epoch {epoch + 1}/{n_epochs}, Loss = {loss.item():.6f}")

    flux_model.eval()
    return flux_model


# =============================================================================
# Prediction Functions
# =============================================================================

def predict_eigenfunction_direct(psi_current, K_eigvecs, flux_model, n_steps):
    """
    - Projects psi to eigenfunction coordinates: phi = (psi @ K_eigvecs).real
    - Passes eigenfunctions directly to trained flux_model NN
    - NN outputs full future trajectory in one shot

    Args:
        psi_current: Current lifted state, shape (1, n_obs) or (n_samples, n_obs)
        K_eigvecs: Eigenvectors from EDMD, shape (n_obs, n_obs)
        flux_model: Trained TimeSeriesNet that maps eigenfunctions -> future flux
        n_steps: Number of steps to predict (must match flux_model output_dim)

    Returns:
        flux_predicted: Predicted flux trajectory, shape (n_samples, n_steps)
    """
    # Ensure 2D
    if psi_current.ndim == 1:
        psi_current = psi_current.reshape(1, -1)

    # Project to eigenfunction coordinates
    eigenfunctions = (psi_current @ K_eigvecs).real

    # Convert to tensor and predict
    eigenfunc_tensor = torch.tensor(eigenfunctions, dtype=torch.float32)

    with torch.no_grad():
        flux_predicted = flux_model(eigenfunc_tensor).numpy()

    return flux_predicted


def predict_iterative_K(psi_current, K, n_steps, reconstruction_fn, reconstruction_kwargs):
    """
    - For each step k=1..n_steps:
      - Applies K matrix iteratively: psi_k = psi_current @ K^k
      - Uses reconstruction_fn to map back to state space
      - Extracts flux (last element of reconstructed Hankel)
    - Returns full trajectory 

    Args:
        psi_current: Current lifted state, shape (n_samples, n_obs)
        K: Koopman operator matrix, shape (n_obs, n_obs)
        n_steps: Prediction horizon (returns trajectory of this length)
        reconstruction_fn: Either reconstruct_nn or reconstruct_koopman_modes
        reconstruction_kwargs: Dict of additional args for reconstruction_fn

    Returns:
        flux_predicted: Full trajectory, shape (n_samples, n_steps)
    """
    # Ensure 2D
    if psi_current.ndim == 1:
        psi_current = psi_current.reshape(1, -1)

    n_samples = psi_current.shape[0]
    flux_predicted = np.zeros((n_samples, n_steps))

    # Iteratively apply K
    psi_evolved = psi_current.copy()

    for k in range(n_steps):
        # Apply K once more: psi_{t+k+1} = psi_{t+k} @ K
        psi_evolved = psi_evolved @ K

        # Reconstruct state
        H_reconstructed = reconstruction_fn(psi_evolved, **reconstruction_kwargs)

        # Extract flux (last element of Hankel row)
        flux_predicted[:, k] = H_reconstructed[:, -1]

    return flux_predicted


def predict_hybrid(psi_current, K_eigvecs, K_eigvals, n_steps,
                   reconstruction_fn, reconstruction_kwargs,
                   stability_threshold=1.01):
    """
    - Projects to eigenfunctions: phi = psi @ K_eigvecs
    - For each step k=1..n_steps:
      - Evolves analytically: phi_k = phi * (lambda^k) (element-wise)
      - Optionally truncates unstable modes (|lambda| > threshold)
      - Reconstructs to observable space: psi_k = K_eigvecs @ phi_k
      - Uses reconstruction_fn to get flux at step k
    - Returns full trajectory

    Args:
        psi_current: Current lifted state, shape (n_samples, n_obs)
        K_eigvecs: Eigenvector matrix, shape (n_obs, n_obs)
        K_eigvals: Eigenvalues, shape (n_obs,)
        n_steps: Prediction horizon (returns trajectory of this length)
        reconstruction_fn: Either reconstruct_nn or reconstruct_koopman_modes
        reconstruction_kwargs: Dict of additional args
        stability_threshold: Truncate modes with |lambda| > this (default 1.01)

    Returns:
        flux_predicted: Full trajectory, shape (n_samples, n_steps)
    """
    # Ensure 2D
    if psi_current.ndim == 1:
        psi_current = psi_current.reshape(1, -1)

    n_samples = psi_current.shape[0]
    n_obs = psi_current.shape[1]
    flux_predicted = np.zeros((n_samples, n_steps))

    # Project to eigenfunction coordinates: phi = psi @ V
    # phi[i] corresponds to eigenvalue lambda[i]
    phi_current = psi_current @ K_eigvecs  # Shape: (n_samples, n_obs), complex

    # Identify stable modes
    stable_mask = np.abs(K_eigvals) <= stability_threshold

    for k in range(n_steps):
        step = k + 1  # Steps ahead (1, 2, ..., n_steps)

        # Analytical evolution: phi_k = phi_0 * lambda^k
        lambda_powers = K_eigvals ** step

        # Zero out unstable modes
        lambda_powers_stable = lambda_powers.copy()
        lambda_powers_stable[~stable_mask] = 0.0

        # Evolved eigenfunction values
        phi_evolved = phi_current * lambda_powers_stable  # Shape: (n_samples, n_obs)

        # Reconstruct to observable space: psi_k = V @ phi_k
        # Note: phi_evolved is row vectors, so we need psi = phi @ V^{-1}
        # But V @ diag(lambda^k) @ V^{-1} applied to psi gives psi @ V @ diag(lambda^k) @ V^{-1}
        # Since we have phi = psi @ V, we need psi_evolved = phi_evolved @ V^{-1}
        V_inv = np.linalg.pinv(K_eigvecs)
        psi_evolved = phi_evolved @ V_inv  # Shape: (n_samples, n_obs)

        # Reconstruct state using the provided function
        H_reconstructed = reconstruction_fn(psi_evolved, **reconstruction_kwargs)

        # Extract flux (last element of Hankel row)
        flux_predicted[:, k] = H_reconstructed[:, -1]

    return flux_predicted
