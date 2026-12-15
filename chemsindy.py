"""
chemsindy.py

Data-driven recovery of chemical reaction networks from concentration
time series using sparse identification.

The workflow follows Algorithm 2 in the revised manuscript:

  1. Build the mass-action dictionary.
  2. Select the STLS threshold tau by leave-one-experiment-out
     cross-validation.
  3. Recover a sparse coefficient matrix C_stls.
  4. Validate that C_stls is mass-action admissible.
  5. Build the candidate complex set

         Q_cand = Q_react U {0} U Q_<=1

     and the corresponding matrices Q_cand and C_cand.
  6. Select the Kirchhoff sparsity weight lambda by cross-validation.
  7. Solve the penalised Kirchhoff optimisation problem.

The default and recommended formulation is the integral SINDy form. The
differential form is mainly provided for comparisons.
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import networkx as nx
from scipy.interpolate import make_interp_spline

def matrix_ODE(t,Y,C):
    """
    ----------
    Computes the ODE of a Chemical Mechanism using its Coefficient Matrix
    ----------
    Parameters 
    ----------
    Y  : float array - vector of species' concentrations
    C  : float array - coefficient matrix
    """
    s = len(Y)
    dvec = np.zeros(s)
    for i in range(s):
        for j in range(i+1):
            Y = np.hstack((Y,Y[i]*Y[j]))
    #Y = np.hstack((np.ones(1),Y))
    for k in range(s):
        dvec[k] = C[k]@Y.T        
    return dvec

def select_experiments(X, npts, experiment_indices):
    """
    Select a subset of experiments from a columnwise multi-experiment matrix.

    Parameters
    ----------
    X : ndarray, shape (M, n_experiments * npts)
        Multi-experiment data matrix.
    npts : int
        Number of time points per experiment.
    experiment_indices : sequence of int
        Indices of the experiments to select.

    Returns
    -------
    ndarray, shape (M, len(experiment_indices) * npts)
    """
    blocks = []
    for k in experiment_indices:
        start = k * npts
        end = (k + 1) * npts
        blocks.append(X[:, start:end])
    return np.hstack(blocks)


def build_dictionary(labels, data):
    """
    Build the mass-action dictionary matrix.

    The rows are:
      - all single-species terms,
      - all mixed and squared terms of total degree 2,

    in the same order used by the benchmark data generator.

    Parameters
    ----------
    labels : list of str
        Species labels.
    data : ndarray, shape (M, T)
        Multi-experiment concentration data.

    Returns
    -------
    dictionary : ndarray, shape (N, T)
        Dictionary matrix.
    dict_labels : list of str
        Labels of the dictionary rows.
    """
    dictionary = data.copy()
    dict_labels = list(labels)
    M = len(labels)

    for i in range(M):
        for j in range(i + 1):
            yi = data[i, :].reshape(1, -1)
            yj = data[j, :].reshape(1, -1)
            dictionary = np.vstack((dictionary, yi * yj))
            dict_labels.append(f"{labels[i]}*{labels[j]}")

    return dictionary, dict_labels


def build_stoichiometry_matrix_from_labels(species, dict_labels):
    """
    Build the full complex stoichiometry matrix Q in dictionary order.

    Parameters
    ----------
    species : list of str
        Species names.
    dict_labels : list of str
        Dictionary row labels, e.g. ['A', ..., 'A*cat'].

    Returns
    -------
    ndarray of int, shape (len(species), len(dict_labels))
    """
    M = len(species)
    N = len(dict_labels)
    Q = np.zeros((M, N), dtype=int)

    for col, label in enumerate(dict_labels):
        for term in label.split("*"):
            term = term.strip()
            if term == "0":
                continue
            if term not in species:
                raise ValueError(f"Unknown species {term!r} in label {label!r}")
            row = species.index(term)
            Q[row, col] += 1

    return Q


def build_ivp_matrix(npts, X):
    """
    Build the initial-value matrix.

    Each column of the returned matrix is the initial condition of its
    corresponding experiment.

    Parameters
    ----------
    npts : int
        Number of time points per experiment.
    X : ndarray, shape (M, W * npts)
        Multi-experiment data matrix.

    Returns
    -------
    ndarray, shape (M, W * npts)
    """
    M = X.shape[0]
    W = X.shape[1] // npts
    X_ivp = np.zeros((M, 0))

    for k in range(W):
        x0 = X[:, k * npts]
        block = np.repeat(x0[:, None], npts, axis=1)
        X_ivp = np.hstack((X_ivp, block))

    return X_ivp


def build_int_dif_matrix(t_eval, w, spline_deg=3, spline_type="not-a-knot"):
    """
    Build multi-experiment integration and differentiation matrices using
    cubic splines.

    Parameters
    ----------
    t_eval : ndarray, shape (npts,)
        Time grid.
    w : int
        Number of experiments.
    spline_deg : int
        Spline degree.
    spline_type : str
        Boundary condition type.

    Returns
    -------
    J : ndarray, shape (w*npts, w*npts)
        Multi-experiment cumulative integration matrix.
    L : ndarray, shape (w*npts, w*npts)
        Multi-experiment differentiation matrix.
    """
    t_eval = np.asarray(t_eval, dtype=float)
    npts = len(t_eval)

    int_matrix = np.zeros((npts, npts))
    dif_matrix = np.zeros((npts, npts))

    for i in range(npts):
        y = np.zeros(npts)
        y[i] = 1.0
        spl = make_interp_spline(
            t_eval,
            y,
            k=spline_deg,
            bc_type=spline_type,
        )
        int_matrix[i, :] = (
            spl.antiderivative()(t_eval)
            - spl.antiderivative()(t_eval[0])
        )
        dif_matrix[i, :] = spl.derivative()(t_eval)

    J = np.kron(np.eye(w), int_matrix)
    L = np.kron(np.eye(w), dif_matrix)

    return J, L


def itls(D, Y, threshold=0.5):
    """
    Sequentially thresholded least squares (STLS).

    Parameters
    ----------
    D : ndarray, shape (N, T)
        Dictionary matrix, already transformed if using the integral form.
    Y : ndarray, shape (M, T)
        Right-hand side. For integral SINDy use Y = X - X_ivp.
    threshold : float
        Sparsity threshold tau.

    Returns
    -------
    C : ndarray, shape (M, N)
        Sparse coefficient matrix.
    """
    M, _ = Y.shape
    N = D.shape[0]
    C = np.zeros((M, N))

    for row in range(M):
        keep = np.arange(N)
        y = Y[row, :]

        while True:
            w_ls, *_ = np.linalg.lstsq(D[keep, :].T, y, rcond=None)
            keep_new = keep[np.abs(w_ls) >= threshold]

            if np.array_equal(keep_new, keep):
                break

            keep = keep_new

        C[row, keep] = w_ls

    return C


def fit_stls_integral(X, t_eval, tau, species):
    """
    Fit a sparse integral SINDy model using the provided species labels.

    Parameters
    ----------
    X : ndarray, shape (M, W*npts)
        Multi-experiment data matrix.
    t_eval : ndarray, shape (npts,)
        Time grid.
    tau : float
        STLS threshold.
    species : list of str
        Species labels.

    Returns
    -------
    C_stls : ndarray, shape (M, N)
        Recovered coefficient matrix.
    species : list of str
        The provided species labels.
    dict_labels : list of str
        Full dictionary labels.
    """
    D, dict_labels = build_dictionary(species, X)
    npts = len(t_eval)
    W = X.shape[1] // npts

    J, _ = build_int_dif_matrix(t_eval, W)
    X0 = build_ivp_matrix(npts, X)

    C = itls(D @ J, X - X0, threshold=tau)
    return C, species, dict_labels


def fit_stls_differential(X, t_eval, tau, species):
    """
    Fit a sparse differential SINDy model using the provided species labels.

    Parameters
    ----------
    X : ndarray, shape (M, W*npts)
        Multi-experiment data matrix.
    t_eval : ndarray, shape (npts,)
        Time grid.
    tau : float
        STLS threshold.
    species : list of str
        Species labels.

    Returns
    -------
    C_stls : ndarray, shape (M, N)
        Recovered coefficient matrix.
    species : list of str
        The provided species labels.
    dict_labels : list of str
        Full dictionary labels.
    """
    D, dict_labels = build_dictionary(species, X)
    npts = len(t_eval)
    W = X.shape[1] // npts

    _, L = build_int_dif_matrix(t_eval, W)
    C = itls(D, X @ L, threshold=tau)
    return C, species, dict_labels


def validate_mass_action(C, Q_full, species, tol=1e-8):
    """
    Check whether a recovered coefficient matrix is mass-action admissible.

    For every species i and dictionary column j: if C[i,j] < 0, then
    complex j must contain species i, i.e. Q_full[i,j] > 0.

    Parameters
    ----------
    C : ndarray, shape (M, N)
        Recovered coefficient matrix.
    Q_full : ndarray, shape (M, N)
        Full stoichiometry matrix in dictionary order.
    species : list of str
        Species labels.
    tol : float
        Numerical tolerance.

    Returns
    -------
    valid : bool
    violations : list of tuple (species, column index)
    """
    violations = []
    C = C + 0.0

    for i, _ in enumerate(species):
        for j in range(C.shape[1]):
            if C[i, j] < -tol and Q_full[i, j] == 0:
                violations.append((species[i], j))

    return len(violations) == 0, violations


def project_mass_action(C, Q_full, species, tol=1e-8):
    """
    Zero out mass-action-invalid negative entries.

    For each species i and column j, if C[i, j] < 0 but Q_full[i, j] == 0,
    then the negative coefficient is chemically impossible and is set to 0.

    Parameters
    ----------
    C : ndarray, shape (M, N)
        Recovered coefficient matrix.
    Q_full : ndarray, shape (M, N)
        Full stoichiometry matrix in dictionary order.
    species : list of str
        Species labels.
    tol : float
        Numerical tolerance.

    Returns
    -------
    C_proj : ndarray, shape (M, N)
        Mass-action-projected coefficient matrix.
    n_violations : int
        Number of invalid entries that were zeroed.
    """
    C_proj = C.copy()
    n_violations = 0

    for i, _ in enumerate(species):
        for j in range(C.shape[1]):
            if C_proj[i, j] < -tol and Q_full[i, j] == 0:
                C_proj[i, j] = 0.0
                n_violations += 1

    return C_proj, n_violations


def build_candidate_matrices(
    C_stls,
    Q_full,
    dict_labels,
    species,
    tau,
    p_cand=1,
    include_zero=True,
):
    """
    Build the candidate matrices Q_cand and C_cand from the recovered
    coefficient matrix.

    The candidate set is

        Q_cand = Q_react U {0} U Q_<=1

    where Q_react is the set of complexes whose columns in C_stls have
    max |coefficient| >= tau, Q_<=1 is the set of all single-species
    complexes, and {0} is the synthetic zero complex.

    Parameters
    ----------
    C_stls : ndarray, shape (M, N)
        Recovered sparse coefficient matrix.
    Q_full : ndarray, shape (M, N)
        Full stoichiometry matrix.
    dict_labels : list of str, length N
        Dictionary row labels.
    species : list of str
        Species labels.
    tau : float
        STLS threshold, used to select reactant columns.
    p_cand : int
        Candidate degree. Currently only p_cand=1 is supported by the
        revised automatic procedure.
    include_zero : bool
        If True, append the synthetic zero complex.

    Returns
    -------
    Q_cand : ndarray, shape (M, n_c)
        Candidate stoichiometry matrix, including zero column.
    C_cand : ndarray, shape (M, n_c)
        Candidate coefficient matrix. The zero complex column is zeros.
    candidate_labels : list of str
        Labels of candidate complexes in column order.
    """
    if p_cand != 1:
        raise NotImplementedError("Only p_cand=1 is supported automatically.")

    M = len(species)
    col_norms = np.max(np.abs(C_stls), axis=0)
    reactant_idx = np.where(col_norms >= tau)[0]
    reactant_labels = [dict_labels[j] for j in reactant_idx]

    singleton_labels = list(species)

    candidate_labels = []
    for lab in reactant_labels + singleton_labels:
        if lab not in candidate_labels:
            candidate_labels.append(lab)

    if include_zero and "0" not in candidate_labels:
        candidate_labels.append("0")

    n_c = len(candidate_labels)
    Q_cand = np.zeros((M, n_c), dtype=int)
    C_cand = np.zeros((M, n_c), dtype=float)

    for j, lab in enumerate(candidate_labels):
        if lab == "0":
            Q_cand[:, j] = 0
            C_cand[:, j] = 0.0
            continue

        if lab not in dict_labels:
            raise ValueError(f"Candidate label {lab!r} not found in dictionary.")

        full_idx = dict_labels.index(lab)
        Q_cand[:, j] = Q_full[:, full_idx]
        C_cand[:, j] = C_stls[:, full_idx]

    return Q_cand, C_cand, candidate_labels


def solve_kirchhoff(Q_cand, C_cand, lam=0.0, solver=cp.OSQP):
    """
    Solve the penalised Kirchhoff graph-recovery problem.

    Minimises
        || C_cand - Q_cand K ||_F^2
          + lam * || K - diag(K) ||_1

    subject to K being a Kirchhoff matrix:
        K_ij >= 0 for i != j,
        K_ii <= 0,
        sum_i K_ij = 0.

    Parameters
    ----------
    Q_cand : ndarray, shape (M, n_c)
        Candidate stoichiometry matrix.
    C_cand : ndarray, shape (M, n_c)
        Candidate coefficient matrix.
    lam : float
        Sparsity penalty weight for off-diagonal entries.
    solver : cvxpy solver
        QP solver, defaults to cvxpy.OSQP.

    Returns
    -------
    ndarray, shape (n_c, n_c)
        Estimated Kirchhoff matrix.
    """
    n_c = Q_cand.shape[1]
    K = cp.Variable((n_c, n_c))

    fit = cp.sum_squares(Q_cand @ K - C_cand)
    offdiag_penalty = cp.sum(K) - cp.trace(K)
    objective = cp.Minimize(fit + lam * offdiag_penalty)

    constraints = []
    constraints.append(cp.sum(K, axis=0) == 0)

    offdiag_mask = np.ones((n_c, n_c), dtype=bool)
    np.fill_diagonal(offdiag_mask, False)
    constraints.append(K[offdiag_mask] >= 0)
    constraints.append(cp.diag(K) <= 0)

    problem = cp.Problem(objective, constraints)

    try:
        problem.solve(solver=solver)
    except cp.error.SolverError:
        warnings.warn("Primary solver failed; falling back to ECOS.")
        problem.solve(solver=cp.ECOS)

    if K.value is None:
        raise RuntimeError("Kirchhoff optimisation failed.")

    return K.value

def threshold_kirchhoff(K, threshold=0.0):
    """
    Threshold small off-diagonal entries of a Kirchhoff matrix.

    Entries whose absolute value is below the threshold are set to zero.
    Diagonal entries are then reset to preserve column sums equal to zero.

    Parameters
    ----------
    K : ndarray, shape (n, n)
        Estimated Kirchhoff matrix.
    threshold : float
        Entries smaller than this value are treated as negligible.

    Returns
    -------
    ndarray, shape (n, n)
        Thresholded Kirchhoff matrix.
    """
    K = K.copy()
    n = K.shape[0]

    for j in range(n):
        col = K[:, j].copy()
        col[j] = 0.0
        col[np.abs(col) < threshold] = 0.0
        K[:, j] = col
        K[j, j] = -np.sum(col)

    return K

def make_lambda_grid(Q_cand, C_cand, n_points=30, epsilon_Lambda=1e-12, epsilon_lambda=2):
    """
    Build a data-driven log-spaced grid for the Kirchhoff penalty lambda.

    The grid is centred around the penalty value at which the data-fit term
    and the off-diagonal sparsity term have equal magnitude in the
    unpenalised Kirchhoff problem.

    Parameters
    ----------
    Q_cand : ndarray, shape (M, n_c)
        Candidate stoichiometry matrix.
    C_cand : ndarray, shape (M, n_c)
        Candidate coefficient matrix.
    n_points : int
        Number of grid points. Default is 30.

    Returns
    -------
    ndarray, shape (n_points,)
        Log-spaced penalty grid. If the unpenalised solution has negligible
        off-diagonal mass, the grid is replaced by [0.0].
    """
    K0 = solve_kirchhoff(Q_cand, C_cand, lam=0.0)

    S0 = np.sum(K0) - np.trace(K0)

    if S0 <= epsilon_Lambda:
        return np.array([0.0])

    R0 = np.linalg.norm(C_cand - Q_cand @ K0, "fro") ** 2
    lam_ref = R0 / S0

    return np.logspace(
        np.log10(lam_ref) - epsilon_lambda,
        np.log10(lam_ref) + epsilon_lambda,
        n_points,
    )


def embed_candidate_coefficients(C_cand, candidate_labels, dict_labels, Q_cand, K):
    """
    Embed the graph-recovered coefficients back into the full dictionary.

    Parameters
    ----------
    C_cand : ndarray, shape (M, n_c)
        Candidate coefficient matrix used in the optimisation.
    candidate_labels : list of str
        Candidate complex labels.
    dict_labels : list of str
        Full dictionary labels.
    Q_cand : ndarray, shape (M, n_c)
        Candidate stoichiometry matrix.
    K : ndarray, shape (n_c, n_c)
        Estimated Kirchhoff matrix.

    Returns
    -------
    C_full : ndarray, shape (M, N)
        Coefficient matrix with graph-recovered columns embedded into the
        full dictionary ordering.
    """
    M = Q_cand.shape[0]
    N = len(dict_labels)
    C_graph = Q_cand @ K

    C_full = np.zeros((M, N))

    for j, lab in enumerate(candidate_labels):
        if lab == "0":
            continue
        full_idx = dict_labels.index(lab)
        C_full[:, full_idx] = C_graph[:, j]

    return C_full


def _mean_and_se(values):
    """Return mean and standard error of the mean."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, se


def _one_standard_error_rule(grid, means, ses):
    """Select the sparsest parameter within one standard error of the best."""
    best_idx = int(np.argmin(means))
    threshold = means[best_idx] + ses[best_idx]

    selected_idx = best_idx
    for i in range(len(grid)):
        if means[i] <= threshold:
            selected_idx = i

    return grid[selected_idx]


def select_tau_cv(
    X,
    t_eval,
    tau_grid,
    species,
    method="int",
    verbose=False,
):
    """
    Select the STLS threshold tau by leave-one-experiment-out CV.

    Invalid mass-action entries are projected to zero before computing the
    held-out residual.

    Parameters
    ----------
    X : ndarray, shape (M, W*npts)
        Multi-experiment data matrix.
    t_eval : ndarray, shape (npts,)
        Time grid.
    tau_grid : sequence of float
        Candidate thresholds.
    species : list of str
        Species labels, used for dictionary building.
    method : str
        'int' or 'dif'.
    verbose : bool
        If True, print CV progress.

    Returns
    -------
    tau_hat : float
    errors : ndarray, shape (len(tau_grid), W)
    """
    npts = len(t_eval)
    W = X.shape[1] // npts
    tau_grid = np.asarray(tau_grid, dtype=float)

    fold_cache = []
    for k in range(W):
        train_idx = [t for t in range(W) if t != k]
        X_train = select_experiments(X, npts, train_idx)
        X_test = X[:, k * npts:(k + 1) * npts]

        if method == "int":
            D_train, dict_labels_train = build_dictionary(species, X_train)
            J_train, _ = build_int_dif_matrix(t_eval, len(train_idx))
            A_train = D_train @ J_train
            X0_train = build_ivp_matrix(npts, X_train)
            Y_train = X_train - X0_train

            D_test, _ = build_dictionary(species, X_test)
            J_test, _ = build_int_dif_matrix(t_eval, 1)
            A_test = D_test @ J_test
            X0_test = build_ivp_matrix(npts, X_test)
            Y_test = X_test - X0_test

        elif method == "dif":
            D_train, dict_labels_train = build_dictionary(species, X_train)
            _, L_train = build_int_dif_matrix(t_eval, len(train_idx))
            A_train = D_train
            Y_train = X_train @ L_train

            D_test, _ = build_dictionary(species, X_test)
            _, L_test = build_int_dif_matrix(t_eval, 1)
            A_test = D_test
            Y_test = X_test @ L_test

        else:
            raise ValueError("method must be 'int' or 'dif'.")

        Q_full_train = build_stoichiometry_matrix_from_labels(
            species,
            dict_labels_train,
        )

        fold_cache.append((Y_train, A_train, Q_full_train, Y_test, A_test))

    errors = np.zeros((len(tau_grid), W))

    for i, tau in enumerate(tau_grid):
        for k, (Y_train, A_train, Q_full_train, Y_test, A_test) in enumerate(fold_cache):
            C = itls(A_train, Y_train, threshold=tau)
            C, _ = project_mass_action(C, Q_full_train, species)

            resid = Y_test - C @ A_test
            errors[i, k] = np.linalg.norm(resid, "fro") ** 2

        if verbose:
            print(
                f"tau = {tau:.3e}, mean residual = {errors[i].mean():.3e}"
            )

    means, ses = zip(*[_mean_and_se(errors[i]) for i in range(len(tau_grid))])
    tau_hat = _one_standard_error_rule(
        tau_grid,
        np.array(means),
        np.array(ses),
    )

    return tau_hat, errors


def select_lambda_cv(
    X,
    t_eval,
    tau_hat,
    species,
    lambda_grid,
    method="int",
    verbose=False,
):
    """
    Select the Kirchhoff penalty lambda by leave-one-experiment-out CV.

    For each candidate lambda:
      - Fit C_stls on all experiments except the held-out one using tau_hat.
      - Project mass-action-invalid entries.
      - Build candidate matrices.
      - Solve the penalised Kirchhoff problem.
      - Predict the held-out experiment and evaluate the residual.

    Parameters
    ----------
    X : ndarray, shape (M, W*npts)
        Multi-experiment data matrix.
    t_eval : ndarray
        Time grid.
    tau_hat : float
        Selected STLS threshold.
    species : list of str
        Species labels.
    lambda_grid : sequence of float
        Candidate penalty weights.
    method : str
        'int' or 'dif'.
    verbose : bool
        Print progress.

    Returns
    -------
    lambda_hat : float
    errors : ndarray, shape (len(lambda_grid), W)
    """
    npts = len(t_eval)
    W = X.shape[1] // npts
    lambda_grid = np.asarray(lambda_grid, dtype=float)

    fold_cache = []
    for k in range(W):
        train_idx = [t for t in range(W) if t != k]
        X_train = select_experiments(X, npts, train_idx)
        X_test = X[:, k * npts:(k + 1) * npts]

        if method == "int":
            D_train, dict_labels_train = build_dictionary(species, X_train)
            J_train, _ = build_int_dif_matrix(t_eval, len(train_idx))
            A_train = D_train @ J_train
            X0_train = build_ivp_matrix(npts, X_train)
            Y_train = X_train - X0_train
            C_train = itls(A_train, Y_train, threshold=tau_hat)

            D_test, _ = build_dictionary(species, X_test)
            J_test, _ = build_int_dif_matrix(t_eval, 1)
            A_test = D_test @ J_test
            X0_test = build_ivp_matrix(npts, X_test)
            Y_test = X_test - X0_test

        elif method == "dif":
            D_train, dict_labels_train = build_dictionary(species, X_train)
            _, L_train = build_int_dif_matrix(t_eval, len(train_idx))
            A_train = D_train
            Y_train = X_train @ L_train
            C_train = itls(A_train, Y_train, threshold=tau_hat)

            D_test, _ = build_dictionary(species, X_test)
            _, L_test = build_int_dif_matrix(t_eval, 1)
            A_test = D_test
            Y_test = X_test @ L_test

        else:
            raise ValueError("method must be 'int' or 'dif'.")

        Q_full_train = build_stoichiometry_matrix_from_labels(
            species,
            dict_labels_train,
        )

        C_train, _ = project_mass_action(C_train, Q_full_train, species)

        Q_cand, C_cand, candidate_labels = build_candidate_matrices(
            C_train,
            Q_full_train,
            dict_labels_train,
            species,
            tau_hat,
        )

        fold_cache.append(
            (
                Q_cand,
                C_cand,
                candidate_labels,
                dict_labels_train,
                Y_test,
                A_test,
            )
        )

    errors = np.zeros((len(lambda_grid), W))

    for i, lam in enumerate(lambda_grid):
        for k, (
            Q_cand,
            C_cand,
            candidate_labels,
            dict_labels_train,
            Y_test,
            A_test,
        ) in enumerate(fold_cache):

            K = solve_kirchhoff(Q_cand, C_cand, lam=lam)
            K = threshold_kirchhoff(K, tau_hat)

            C_graph_full = embed_candidate_coefficients(
                C_cand,
                candidate_labels,
                dict_labels_train,
                Q_cand,
                K,
            )

            resid = Y_test - C_graph_full @ A_test
            errors[i, k] = np.linalg.norm(resid, "fro") ** 2

        if verbose:
            print(
                f"lambda = {lam:.3e}, mean residual = {errors[i].mean():.3e}"
            )

    means, ses = zip(*[_mean_and_se(errors[i]) for i in range(len(lambda_grid))])
    lambda_hat = _one_standard_error_rule(
        lambda_grid,
        np.array(means),
        np.array(ses),
    )

    return lambda_hat, errors

def chemsindy_recover(
    X,
    t_eval,
    species,
    tau_grid,
    lambda_grid=None,
    n_points=30, 
    epsilon_Lambda=1e-12, 
    epsilon_lambda=2,
    method="int",
    verbose=False,
):
    """
    Run the full automatic ChemSINDy recovery pipeline.

    Parameters
    ----------
    X : ndarray, shape (M, W*npts)
        Multi-experiment concentration data.
    t_eval : ndarray, shape (npts,)
        Time grid.
    species : list of str
        Species labels.
    tau_grid : sequence of float
        Candidate STLS thresholds.
    lambda_grid : sequence of float or None
        Candidate Kirchhoff penalty weights. If None, a data-driven grid is
        generated automatically using the unpenalised Kirchhoff solution.
    n_points : int
        Number of points in the Lambda grid
    epsilon_Lambda = float
        Kirchhoff zero-mass tolerance
    epsilon_lambda = float
        Offset for Lambda grid 
        logspace(lambda_ref-epsilon_lambda, lambda_ref+epsilon_lambda, n_points)
    method : str
        'int', 'dif', or 'both'. If 'both', returns a dict with keys
        'int' and 'dif'.
    verbose : bool
        If True, print detailed progress.

    Returns
    -------
    dict or dict of dicts
        If method is 'int' or 'dif', returns a result dict. If method is
        'both', returns {'int': result_int, 'dif': result_dif}.
    """
    if method not in ("int", "dif", "both"):
        raise ValueError("method must be 'int', 'dif', or 'both'.")

    if method == "both":
        res_int = chemsindy_recover(
            X,
            t_eval,
            species,
            tau_grid,
            lambda_grid=lambda_grid,
            method="int",
            verbose=verbose,
        )
        res_dif = chemsindy_recover(
            X,
            t_eval,
            species,
            tau_grid,
            lambda_grid=lambda_grid,
            method="dif",
            verbose=verbose,
        )
        return {"int": res_int, "dif": res_dif}

    npts = len(t_eval)
    W = X.shape[1] // npts

    if verbose:
        print(f"ChemSINDy recovery using {method} formulation")
        print(f"  Species     : {species}")
        print(f"  Experiments : {W}")
        print(f"  Time points : {npts}")

    tau_hat, tau_errors = select_tau_cv(
        X,
        t_eval,
        tau_grid,
        species,
        method=method,
        verbose=verbose,
    )

    if verbose:
        print(f"Selected tau = {tau_hat:.3e}")

    if method == "int":
        C_stls, species, dict_labels_full = fit_stls_integral(
            X,
            t_eval,
            tau_hat,
            species,
        )
    else:
        C_stls, species, dict_labels_full = fit_stls_differential(
            X,
            t_eval,
            tau_hat,
            species,
        )

    Q_full = build_stoichiometry_matrix_from_labels(species, dict_labels_full)

    C_stls, n_violations = project_mass_action(C_stls, Q_full, species)

    valid, violations = validate_mass_action(C_stls, Q_full, species)

    if verbose:
        print(f"Mass-action valid: {valid}")
        print(f"Projected violations: {n_violations}")
        if not valid:
            print(f"Remaining violations: {violations}")

    Q_cand, C_cand, candidate_labels = build_candidate_matrices(
        C_stls,
        Q_full,
        dict_labels_full,
        species,
        tau_hat,
    )

    if verbose:
        print(f"Candidate complexes: {candidate_labels}")

    if lambda_grid is None:
        lambda_grid = make_lambda_grid(
            Q_cand, 
            C_cand, 
            n_points=30,
            epsilon_Lambda=1e-12, 
            epsilon_lambda=2
        )

        if verbose:
            print(f"Data-driven lambda grid:")
            print(f"  min = {lambda_grid[0]:.3e}")
            print(f"  max = {lambda_grid[-1]:.3e}")
            print(f"  n_points = {len(lambda_grid)}")

    lambda_hat, lambda_errors = select_lambda_cv(
        X,
        t_eval,
        tau_hat,
        species,
        lambda_grid,
        method=method,
        verbose=verbose,
    )

    if verbose:
        print(f"Selected lambda = {lambda_hat:.3e}")

    K_hat = solve_kirchhoff(Q_cand, C_cand, lam=lambda_hat)
    K_hat = threshold_kirchhoff(K_hat, tau_hat)

    C_graph_full = embed_candidate_coefficients(
        C_cand,
        candidate_labels,
        dict_labels_full,
        Q_cand,
        K_hat,
    )

    return {
        "method": method,
        "C_stls": C_stls,
        "C_graph": C_graph_full,
        "tau_hat": tau_hat,
        "lambda_hat": lambda_hat,
        "Q_cand": Q_cand,
        "C_cand": C_cand,
        "K_hat": K_hat,
        "candidate_labels": candidate_labels,
        "dict_labels": dict_labels_full,
        "validation": (valid, violations),
        "tau_errors": tau_errors,
        "lambda_errors": lambda_errors,
    }


def support_mismatch(C1, C2, tol=1e-8):
    """
    Count the number of entries whose zero/nonzero status differs between
    two coefficient matrices.

    Parameters
    ----------
    C1 : ndarray
    C2 : ndarray
    tol : float
        Numerical tolerance for treating a coefficient as nonzero.

    Returns
    -------
    int
    """
    support1 = np.abs(C1) > tol
    support2 = np.abs(C2) > tol
    return int(np.sum(support1 != support2))


def draw_directed_graph_from_kirchhoff(
    K,
    labels=None,
    title="Graph",
    folder_path="Graph_folder",
    positions=None,
    node_colours=None,
    size=(10, 1),
    threshold=1e-10,
):
    """
    Draw a directed graph from a Kirchhoff matrix.

    Parameters
    ----------
    K : ndarray, shape (n, n)
        Kirchhoff matrix.
    labels : list of str, optional
        Node labels. If None, numeric indices are used.
    title : str
        Plot title and filename stem.
    folder_path : str
        Output folder for the PDF file.
    positions : dict, optional
        Custom node positions.
    node_colours : list, optional
        Node colours.
    size : tuple
        Figure size.
    threshold : float
        Minimum off-diagonal value to draw an edge.
    """
    if K.shape[0] != K.shape[1]:
        raise ValueError("Kirchhoff matrix must be square.")

    n = K.shape[0]
    if labels is None:
        labels = list(range(n))
    elif len(labels) != n:
        raise ValueError("labels must have the same length as K.")

    A = -K.copy()
    np.fill_diagonal(A, 0)

    G = nx.DiGraph()
    for i in range(n):
        for j in range(n):
            weight = A[i, j]
            if weight > threshold:
                G.add_edge(labels[i], labels[j], weight=weight)

    used_labels = set(u for edge in G.edges() for u in edge)

    if positions is not None:
        pos = {lab: positions[lab] for lab in used_labels if lab in positions}
    else:
        pos = nx.circular_layout(G)

    plt.figure(figsize=size)
    nx.draw(
        G,
        pos,
        with_labels=True,
        labels={node: node for node in G.nodes()},
        node_color=[node_colours[node] for node in G.nodes()],
        edge_color="gray",
        node_size=2000,
        font_size=12,
        font_color="white",
        arrows=True,
    )

    label_to_index = {lab: idx for idx, lab in enumerate(labels)}
    edge_labels = {}
    for i, j in G.edges():
        weight = -K[label_to_index[j], label_to_index[i]]
        if abs(weight) > threshold:
            edge_labels[(i, j)] = f"{np.round(weight, 4)}"

    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=10,
        label_pos=0.3,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7),
    )

    plt.title(title)
    os.makedirs(folder_path, exist_ok=True)
    out_path = os.path.join(folder_path, f"{title}.pdf")
    plt.savefig(out_path, transparent=False, bbox_inches="tight")
    plt.show()

# LEGACY FUNCTIONS (TO BE REMOVED IN A FUTURE VERSION)
def reduce_model(C,M,N,D_labels):
    """
    Reduces the model for Kirchhoff matrix computation
    
    Parameters:
    C (np.ndarray): A NumPy array. (The coefficient matrix found by SINDy)
    s (int): Number of species
    
    Returns:
    S (np.ndarray): The reduced stoichiometry matrix of the identified system
    C_red (np.ndarray): The reduced coefficient matrix of the identified system
    
    """
                 
    C_red, indx = remove_zero_columns(C)
    S = generate_stoichiometry_matrix(M,N)
                 
    S_red      = np.zeros((M,len(indx)))
    labels_red = []
    for i in range(len(indx)):
        S_red[:,i] = S[:,indx[i]]
        labels_red.append(D_labels[indx[i]])
    
    return C_red, S_red, labels_red

def reduce_model2(C, M, N, D_labels):
    """
    Reduces the model for Kirchhoff matrix computation.
    Always keeps the first M columns (linear monomials), and filters remaining columns (quadratic monomials onwards)
    by removing zero-only ones. Updates D_labels and stoichiometry matrix accordingly.
    """
    # Split the matrix
    C_fixed = C[:, :M]     # always keep
    C_rest  = C[:, M:]     # subject to filtering

    # Filter the remaining part
    C_rest_red, rest_indices = remove_zero_columns(C_rest)

    # Combine fixed and reduced parts
    C_red = np.hstack((C_fixed, C_rest_red))

    # Build full stoichiometry matrix
    S = generate_stoichiometry_matrix(M, N)

    # Always keep first M columns + filtered remaining columns
    keep_indices = np.concatenate((np.arange(M), M + rest_indices))

    # Reduced stoichiometry
    S_red = S[:, keep_indices]

    # Reduced labels
    labels_red = [D_labels[i] for i in keep_indices]

    return C_red, S_red, labels_red

def remove_zero_columns(C):
    """
    ----------
    Removes columns that contain only zeros from a matrix and returns the filtered matrix
    along with the indices of the remaining columns.
    ----------
    Parameters
    ----------
    C : float array - matrix to be reduced
    ----------
    Returns
    ----------
    C_red             : float array - matrix with zero-only columns removed
    remaining_indices : int array   - array of indexes of active columns after filtering
    """
    # Find nonzero columns
    nonzero_columns = np.any(C != 0, axis=0)
    remaining_indices = np.where(nonzero_columns)[0]
    
    # Select only nonzero columns
    return C[:, nonzero_columns], remaining_indices

def generate_stoichiometry_matrix(M,N):
    """
    ----------
    Generates a stoichiometry matrix S for n variables including pairwise combinations and a constant term.
    ----------
    Parameters
    ----------
    M : int - Number of features
    N : int - Number of quadratic combinations of features
    ----------
    Returns
    ----------
    S : int array - Stoichiometry matrix of shape (n, (n+1)(n+2)/2).
    """
    variables = [f"x{i+1}" for i in range(M)]
    
    # Generate pairwise combinations
    for i in range(M):
        for j in range(i + 1):
            variables.append(variables[i] + "*" + variables[j])
    
    # Insert constant term at the beginning
    #variables.insert(0, '1')
    
    # Initialize stoichiometry matrix
    S = np.zeros((M, N), dtype=int)
    
    # Fill matrix
    for col, var in enumerate(variables):
        #if var == '1':
            #continue  # The constant term has no active rows
        terms = var.split('*')
        for term in terms:
            row = int(term[1:]) - 1  # Extract index from 'xN'
            S[row, col] += 1  # Increment by 1, add 2 if it's a squared term

    return S