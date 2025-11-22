import numpy as np

def edmd(X, Y, dictionary):
    """
    Performs the core EDMD computation.
    """
    print("Running EDMD...")

    print(f"X.shape: {X.shape}")
    print(f"Y.shape: {Y.shape}")

    # Evaluate the dictionary on the snapshot pairs
    Psi_X = dictionary(X)
    Psi_Y = dictionary(Y)
    print(f"Psi_X.shape: {Psi_X.shape}")
    print(f"Psi_Y.shape: {Psi_Y.shape}")

    M = X.shape[0]

    # Form matrices G and A
    G = (Psi_X.T @ Psi_X) / M
    A = (Psi_X.T @ Psi_Y) / M

    # Compute the finite-dimensional Koopman approximation K
    K = np.linalg.pinv(G) @ A

    # Compute eigenvalues and eigenvectors of K
    # w (eigenvalues): A 1-D array containing the eigenvalues of the input matrix a. 
    # v (eigenvectors): A 2-D array where the columns v[:, i] are the right eigenvectors corresponding to the eigenvalues w[i].
    eigenvalues, eigenvectors = np.linalg.eig(K)

    # Approximate continuous-time eigenvalues
    # For this problem, we're interested in eigenvalues from linearization
    # so we will analyze the discrete-time ones directly.

    print("EDMD complete.")
    return eigenvalues, eigenvectors, K
