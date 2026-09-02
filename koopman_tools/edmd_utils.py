import numpy as np
import scipy.linalg as la

def edmd(X, Y, dictionary, lambda_ridge=0):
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

    # Compute the finite-dimensional Koopman approximation K WITH ridge regularization
    K = np.linalg.solve(G + lambda_ridge * np.eye(Psi_X.shape[1]), A)

    # Compute eigenvalues and eigenvectors of K
    # w (eigenvalues): A 1-D array containing the eigenvalues of the input matrix a. 
    # v (eigenvectors): A 2-D array where the columns v[:, i] are the right eigenvectors corresponding to the eigenvalues w[i].
    eigenvalues, eigenvectors = np.linalg.eig(K)

    # Approximate continuous-time eigenvalues
    # For this problem, we're interested in eigenvalues from linearization
    # so we will analyze the discrete-time ones directly.

    print("EDMD complete.")
    print(f"K.shape = {K.shape}")
    return eigenvalues, eigenvectors, K

def _jacobian_row(dictionary, x_row, h=1e-8):
    """
    Helper function for EDMD_WLS.
    Computes the Jacobian of the dictionary at a single observation point using central finite difference.

    J(x) for one row x: shape (k, d).
    - k = number of columns (lifted observables) in the dictionary
    - d = number of columns (observables) in the data (length of time-delay window)
    """
    x = x_row.copy()  # (1, d)
    k = dictionary(x).shape[1]
    d = x.shape[1]
    J = np.zeros((k, d), dtype=float)

    # Compute Jacobian using central finite difference
    for j in range(d):
        xph = x.copy(); xph[0, j] += h
        xmh = x.copy(); xmh[0, j] -= h
        J[:, j] = (dictionary(xph)[0, :] - dictionary(xmh)[0, :]) / (2.0 * h)
    return J

def edmd_wls(X_data, Y_data, X_data_error, Y_data_error, dictionary, rank_cut=0, h = 1e-8):
    """
    EDMD with Weighted Least Squares. 
    For each observation:
    1. Calculates Jacobian using central finite difference
    2. Computes optimized trace(J Σ J^T) for propagated weight matrix
    3. Transform lifted matrices with weights (WLS)

    X_data, Y_data: (n_samples, d)
    X_data_error, Y_data_error: per-lag std devs, same shape (diagonal Σ_i).
    dictionary: maps (n_samples, d) -> (n_samples, k)
    - d = number of columns (observables) in the data (length of time-delay window)
    - k = number of columns (lifted observables) in the dictionary
    """
    # Ensure 2D (if original data isn't time-delay)
    X = X_data.reshape(-1, 1) if X_data.ndim == 1 else X_data
    Y = Y_data.reshape(-1, 1) if Y_data.ndim == 1 else Y_data
    Sx = X_data_error.reshape(-1, 1) if X_data_error.ndim == 1 else X_data_error
    Sy = Y_data_error.reshape(-1, 1) if Y_data_error.ndim == 1 else Y_data_error

    n, d = X.shape
    Psi_X = dictionary(X)  # (n, k)
    Psi_Y = dictionary(Y)  # (n, k)
    k = Psi_X.shape[1]

    # transformed variances for x and y observations (n total)
    s_x = np.zeros(n)
    s_y = np.zeros(n)

    # Calculates transformed variances for each observation
    for i in range(n):
        x_i = X[i:i+1, :]
        y_i = Y[i:i+1, :]

        # Jacobian for observation i
        Jx = _jacobian_row(dictionary, x_i, h=h)
        Jy = _jacobian_row(dictionary, y_i, h=h)

        # Optimized computation of trace(J Σ J^T): sum_j σ_j^2 * ||J[:, j]||^2
        sx2 = (Sx[i, :] ** 2).ravel()
        sy2 = (Sy[i, :] ** 2).ravel()
        s_x[i] = np.sum(sx2 * np.sum(Jx * Jx, axis=0))
        s_y[i] = np.sum(sy2 * np.sum(Jy * Jy, axis=0))

    s = s_x + s_y
    eps = 1e-15
    w = 1.0 / (s + eps) # Inverse of total variance in lifted space + tiny constant

    # Normalize weights (helps stability, doesnt affect results as constant factors cancel out)
    w /= np.median(w)

    # Transform data matrices
    Wsqrt = np.sqrt(w)[:, None]
    Xw = Psi_X * Wsqrt
    Yw = Psi_Y * Wsqrt

    G = Xw.T @ Xw
    A = Xw.T @ Yw

    # EDMD with ridge regularization
    # Solve G @ K = A
    #K = np.linalg.solve(G + lambda_ridge * np.eye(k), A)
    Ug, sg, VgT = np.linalg.svd(G)
    Sg_pseudo_inv = np.diag(1 / sg)
    if rank_cut>0:
        Sg_pseudo_inv[rank_cut:,rank_cut:] = 0.
    inv_G = VgT.T @ Sg_pseudo_inv @ Ug.T
    K = inv_G @ A

    # eigvals, eigvecs = np.linalg.eig(K)
    eigvals, left_vecs, right_vecs = la.eig(K, left=True, right=True)
    return eigvals, right_vecs, left_vecs, K, G

def step_forward(X, K, nsteps=1):

    # Shape of X = (n_samples, n_features)

    X_now = np.zeros_like(X)
    X_next = np.zeros_like(X)
    X_now[:,:] = X[:,:]
    for t in range(0,nsteps):
        X_next[:,:] = (X_now @ K)[:,:]
        X_now[:,:] = X_next[:,:]

    return X_next

def find_best_eigenvector(probability_function, X, eigenvectors):

    n_vectors = eigenvectors.shape[1]

    max_similarity = 0.
    index = 0
    for v in range(0,n_vectors):
        eigenfunction = (X @ eigenvectors[:, v]).real

        eigenfunction_max = np.max((eigenfunction))
        eigenfunction_min = np.min((eigenfunction))
        eigenfunction_abs_min = min(abs(eigenfunction_max),abs(eigenfunction_min))
        eigenfunction = eigenfunction.clip(-eigenfunction_abs_min, eigenfunction_abs_min) / eigenfunction_abs_min

        #est_prob = np.cos(eigenfunction * 0.5*np.pi)
        est_prob = eigenfunction

        similarity = np.abs(np.inner(probability_function, est_prob))
        if similarity>max_similarity:
            max_similarity = similarity
            index = v

    return index


