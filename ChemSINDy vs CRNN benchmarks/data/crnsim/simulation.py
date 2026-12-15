"""
    Simulation routines for CRNSim. 
    Returns a data dictionary ready to be passed to plotting.plot_crn.
"""

import numpy as np
from scipy.integrate import solve_ivp
from tqdm.auto import tqdm
from .moments import _get_moment_ode_func

def run_mf(crn, n0, t_max, t_grid, N_total):
    """
    Run the macroscopic mean-field ODE and sample it on t_grid.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network.
    n0 : array_like of int, shape (M,)
        Initial particle counts.
    t_max : float
        Final time for the ODE integration.
    t_grid : ndarray
        Times at which the solution is sampled.
    N_total : int
        System size used to scale the rate constants (see
        CRN.macroscopic_rate_constants).

    Returns
    -------
    dict with keys:
        "t"    : ndarray
                 The sampling grid.
        "traj" : ndarray of shape (M, len(t_grid))
                 The trajectory rescaled back to count space, so it can
                 be overlaid with SSA / FLCA results on the same axes.
    """
    # Scale initial populations to initial concentrations
    y0 = np.asarray(n0, dtype=float) / N_total
    # Integrate the system
    sol = solve_ivp(lambda t, y: crn.meanfield_rhs(y, N_total),
                    (0, t_max), y0,
                    dense_output=True, 
                    rtol=1e-9, atol=1e-12,)
    # Return in count space so plotting is unchanged.
    return {"t": t_grid, "traj": N_total * sol.sol(t_grid)}

def flca_step(G, psi, dt):
    """
    Perform one Euler step of the FLCA.

    Parameters
    ----------
    G : scipy.sparse.csr_matrix
        The forward generator on the truncated Fock lattice.
    psi : ndarray
        The current probability vector.
    dt : float
        The FLCA time step.

    Returns
    -------
    ndarray
        The updated probability vector, psi + dt * G @ psi.
    """
    return psi + dt * (G @ psi)

def run_flca(crn, G, states, n0_idxs, t_max, dt, N_total):
    """
    Run the FLCA and sample 1D marginals, mean, and median over time.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network.
    G : scipy.sparse.csr_matrix
        The forward generator on the truncated Fock lattice.
    states : list of tuple
        The ordered list of lattice states corresponding to the rows
        and columns of G.
    n0_idxs : int or list of int
        Index (or list of indices) in "states" of the initial
        configuration(s). If a list is given, the initial distribution
        is the uniform mixture over those states.
    t_max : float
        Final time of the simulation.
    dt : float
        Time step of the FLCA update.
    N_total : int
        Maximum total particle number (defines the marginal axis size).

    Returns
    -------
    dict with keys:
        "ca_1d"   : ndarray of shape (M, N_total + 1, n_steps + 1)
                    The 1D marginal of each species over time.
        "mean"    : ndarray of shape (n_steps + 1, M)
                    The mean of each species over time.
        "median"  : ndarray of shape (n_steps + 1, M)
                    The median of each species over time.
    """
    # Normalise the initial-state argument to a list
    if isinstance(n0_idxs, int):
        n0_idxs = [n0_idxs]

    n_steps = int(t_max / dt)
    M = crn.M

    # Initialise the probability vector: uniform mixture over the
    # provided initial states.
    psi = np.zeros(len(states))
    weight = 1.0 / len(n0_idxs)
    for idx in n0_idxs:
        psi[idx] += weight

    ca_1d = np.zeros((M, N_total + 1, n_steps + 1))
    ca_mean = np.zeros((n_steps + 1, M))
    ca_median = np.zeros((n_steps + 1, M))
    states_arr = np.array(states)

    for step in tqdm(range(n_steps + 1), desc="FLCA"):
        for k in range(M):
            marginal = np.bincount(states_arr[:, k], weights=psi, minlength=N_total + 1)
            ca_1d[k, :, step] = marginal
            ca_mean[step, k] = np.sum(np.arange(N_total + 1) * marginal)
            ca_median[step, k] = np.searchsorted(np.cumsum(marginal), 0.5)

        if step < n_steps:
            psi = flca_step(G, psi, dt)

    return {"ca_1d": ca_1d, "mean": ca_mean, "median": ca_median}


def run_flux(crn, G, states, n0_idxs, t_max, dt, N_total):
    """
    Compute time-dependent in-flux and out-flux attractors on the Fock
    lattice, projected to 1D marginals per species.

    The adjacency matrix of the CRN on the lattice is A = G - diag(G),
    so that f_in = A^T @ 1 gives the total propensity arriving at each
    state and f_out = A @ 1 the total propensity leaving it. At each
    time t, the flux is weighted by the probability Psi_t and projected
    onto the 1D marginal of each species.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network.
    G : scipy.sparse.csr_matrix
        The forward generator on the truncated Fock lattice.
    states : list of tuple
        The ordered list of lattice states corresponding to the rows
        and columns of G.
    n0_idxs : int or list of int
        Index (or list of indices) in "states" of the initial
        configuration(s). If a list is given, the initial distribution
        is the uniform mixture over those states.
    t_max : float
        Final time of the simulation.
    dt : float
        Time step of the FLCA update.
    N_total : int
        Maximum total particle number.

    Returns
    -------
    dict with keys:
        "F_in"  : ndarray of shape (M, N_total + 1, n_steps + 1)
                  The time-dependent in-flux, projected per species,
                  normalised columnwise to max 1.
        "F_out" : ndarray of shape (M, N_total + 1, n_steps + 1)
                  The time-dependent out-flux, projected per species,
                  normalised columnwise to max 1.
    """
    from scipy.sparse import diags

    if isinstance(n0_idxs, int):
        n0_idxs = [n0_idxs]

    n_steps = int(t_max / dt)
    M = crn.M
    states_arr = np.array(states)

    # Adjacency matrix: A = G - diag(G)
    A = G - diags(G.diagonal())
    A = A.tocsr()

    ones = np.ones(len(states))
    f_in  = A.T @ ones
    f_out = A   @ ones

    # Initialise the probability vector: uniform mixture over the
    # provided initial states.
    psi = np.zeros(len(states))
    weight = 1.0 / len(n0_idxs)
    for idx in n0_idxs:
        psi[idx] += weight

    F_in  = np.zeros((M, N_total + 1, n_steps + 1))
    F_out = np.zeros((M, N_total + 1, n_steps + 1))

    for step in tqdm(range(n_steps + 1), desc="Flux"):
        weighted_in  = psi * f_in
        weighted_out = psi * f_out

        for k in range(M):
            F_in[k, :, step] = np.bincount(
                states_arr[:, k], weights=weighted_in, minlength=N_total + 1
            )
            F_out[k, :, step] = np.bincount(
                states_arr[:, k], weights=weighted_out, minlength=N_total + 1
            )

        if step < n_steps:
            psi = flca_step(G, psi, dt)

    def norm_cols(arr):
        col_max = arr.max(axis=1, keepdims=True)
        col_max[col_max == 0] = 1.0
        return arr / col_max

    F_in  = norm_cols(F_in)
    F_out = norm_cols(F_out)

    return {"F_in": F_in, "F_out": F_out}

def ssa_step(G_t, states, state_index, current_idx, rng=None):
    """
    Perform one Gillespie step on the Fock lattice.

    Parameters
    ----------
    G_t : scipy.sparse.csr_matrix
        The transpose of the forward generator. Because G_t is
        transposed, its row 'current_idx' contains the outgoing rates
        from the current state to all target states.
    states : list of tuple
        The ordered lattice states.
    state_index : dict
        Mapping from state tuple to its index in 'states'.
    current_idx : int
        Index of the current state in 'states'.
    rng : numpy.random.Generator or None
        Random number generator. If None, a fresh one is created.

    Returns
    -------
    (dt, new_idx) : (float, int)
        Time to the next event and index of the new state. If no
        reaction can fire (total rate is zero), returns (inf, current_idx).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Total rate is the negative of the diagonal entry
    total_rate = -G_t[current_idx, current_idx]

    if total_rate <= 0.0:
        return float("inf"), current_idx

    # Time to next event
    dt = rng.exponential(1.0 / total_rate)

    # Row current_idx contains the outgoing transitions
    row_start = G_t.indptr[current_idx]
    row_end = G_t.indptr[current_idx + 1]
    targets = G_t.indices[row_start:row_end]
    rates = G_t.data[row_start:row_end]

    # Sample the target. The diagonal entry is the loss (negative),
    # so we only sample from the strictly positive off-diagonal entries.
    r = rng.random() * total_rate
    cumulative = 0.0
    for j, rate in zip(targets, rates):
        if j != current_idx:  # skip the diagonal loss term
            cumulative += rate
            if r <= cumulative:
                return dt, j

    # Fallback (should not be reached)
    return dt, current_idx

def run_ssa(crn, G_t, states, index, n0_idx, t_max, n_ssa, rng_seed, t_grid):
    """
    Run SSA trajectories and sample the mean and median on t_grid.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network.
    G_t : scipy.sparse.csr_matrix
        The transpose of the forward generator, used for Gillespie steps.
    states : list of tuple
        The ordered list of lattice states corresponding to the rows
        and columns of G_t.
    index : dict
        Mapping from state tuples to their index in "states".
    n0_idx : int
        Index of the initial state in "states".
    t_max : float
        Final time of the simulation.
    n_ssa : int
        Number of independent trajectories to generate.
    rng_seed : int
        Seed for the random number generator.
    t_grid : ndarray
        Times at which each trajectory is sampled.

    Returns
    -------
    dict with keys:
        "times"  : list of ndarray
                   The event times of each trajectory.
        "states" : list of ndarray
                   The lattice state at each event time of each trajectory.
        "mean"   : ndarray of shape (len(t_grid), M)
                   The ensemble mean of each species, sampled on t_grid.
        "median" : ndarray of shape (len(t_grid), M)
                   The ensemble median of each species, sampled on t_grid.
    """
    rng = np.random.default_rng(rng_seed)
    ssa_times, ssa_states = [], []
    
    for _ in tqdm(range(n_ssa), desc="SSA"):
        t, current_idx = 0.0, n0_idx
        traj_t, traj_s = [0.0], [states[current_idx]]
        while t < t_max:
            dt_jump, next_idx = ssa_step(G_t, states, index, current_idx, rng)
            # Stop if the next jump would exceed t_max, or if no reaction
            # can fire (absorbing state or lattice boundary).
            if dt_jump == float("inf") or t + dt_jump > t_max:
                break
            t += dt_jump
            current_idx = next_idx
            traj_t.append(t)
            traj_s.append(states[current_idx])
        # Pad the trajectory so it extends to t_max with the last state.
        traj_t.append(t_max)
        traj_s.append(traj_s[-1])
        ssa_times.append(np.array(traj_t))
        ssa_states.append(np.array(traj_s))

    # Sample each trajectory on t_grid by taking the last event at or
    # before each sampling time (piecewise-constant path).
    ssa_sampled = np.zeros((n_ssa, len(t_grid), crn.M))
    for i, (traj_t, traj_s) in enumerate(zip(ssa_times, ssa_states)):
        idx = np.clip(np.searchsorted(traj_t, t_grid, side="right") - 1,
                      0, len(traj_t) - 1,)
        ssa_sampled[i] = traj_s[idx]
        
    return {"times":  ssa_times,
            "states": ssa_states,
            "mean":   np.mean(ssa_sampled, axis=0),
            "median": np.median(ssa_sampled, axis=0),}

def run_moments(crn, n0, t_max, t_grid, moment=2, clip_negative=True):
    """
    Run the closed moment ODEs up to "moment" and sample on t_grid.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network instance.
    n0 : array_like of int, shape (M,)
        Initial particle counts.
    t_max : float
        Final time of the integration.
    t_grid : ndarray
        Times at which the solution is sampled.
    moment : int
        The order of the moment expansion.
    clip_negative : bool
        If True, clip the state vector to non-negative values at each
        ODE step.

    Returns
    -------
    dict with keys:
        "t"    : ndarray
                 The sampling grid.
        "traj" : ndarray of shape (M, len(t_grid))
                 The first moments of each species over time.

    Notes
    -----
    The closure is chosen as follows:
    - moment == 1: mean-field closure.
    - moment >= 2: cumulant closure (3rd-order cumulants set to zero).

    For a deterministic initial state n0, the initial values of the
    moments are
        <n_a^{c_a}> = n0[a]^{c_a}
    and
        <n_a^{c_a} n_b^{c_b}> = n0[a]^{c_a} n0[b]^{c_b}.
    """
    ode_func, targets = _get_moment_ode_func(crn,
                                             moment=moment,
                                             clip_negative=clip_negative,)
    
    # Initial moment values: for a deterministic start, all moments
    # factorise as <prod n_a^{c_a}> = prod n0[a]^{c_a}
    y0 = np.zeros(len(targets))
    for i, c in enumerate(targets):
        val = 1.0
        for a, cw in enumerate(c):
            val *= n0[a] ** cw
        y0[i] = val
    
    # Integrate the closed moment system
    sol = solve_ivp(lambda t, y: ode_func(t, y, crn.constants),
                    (0, t_max), y0,
                    dense_output=True,
                    rtol=1e-9, atol=1e-12,)
    
    # Extract only the first moments for plotting
    first_moment_indices = []
    for a in range(crn.M):
        target = tuple(1 if j == a else 0 for j in range(crn.M))
        if target in targets:
            first_moment_indices.append(targets.index(target))
    traj = sol.sol(t_grid)[first_moment_indices, :]
    
    return {"t": t_grid, "traj": traj}

def sim_crn(crn, n0, t_max, n_ssa=200, rng_seed=42, N_max=None,
            methods=["FLCA", "Flux", "SSA", "MF", "Moments"],
            dt_override=None, moment=2):
    """
    Run a unified simulation of a CRN and collect the results for plotting.

    Parameters
    ----------
    crn : CRN
        The chemical reaction network instance.
    n0 : tuple of int, or list of tuple of int
        Initial configuration(s). If a single tuple is given, every
        method uses it. If a list of tuples is given, FLCA and Flux
        start from the uniform mixture over those configurations, while
        SSA, MF, and Moments use the first configuration only.
    t_max : float
        Final time of the simulation.
    n_ssa : int
        Number of SSA trajectories to generate.
    rng_seed : int
        Seed for the SSA random number generator.
    N_max : int or None
        Maximum total particle number for the truncated lattice. If
        None, defaults to sum(n0).
    methods : list of str
        Which methods to run, from ["FLCA", "Flux", "SSA", "MF", "Moments"].
    dt_override : float or None
        Force a specific dt for the FLCA update.
    moment : int
        Order of the moment expansion for the "Moments" method.

    Returns
    -------
    dict
        A data dict with the parameters of the run ("crn", "n0",
        "t_max", "N_total", "n_ssa", "dt", "t_grid") and one entry per
        requested method: "mf_res", "ca_res", "ssa_res", "mom_res",
        "flux_res".

    Notes
    -----
    "Flux" runs an independent FLCA loop internally to compute the
    time-dependent flux attractors. If both "FLCA" and "Flux" are
    requested, the FLCA loop is executed twice.

    When a list of initial configurations is given, the FLCA and Flux
    methods distribute the initial probability mass equally among them.
    The SSA, MF, and Moments methods use only the first configuration.
    """
    # Normalise n0 to a list of configurations
    if isinstance(n0, tuple) and isinstance(n0[0], int):
        n0_list = [n0]
    else:
        n0_list = list(n0)

    # Total particle number: max over all configurations, unless N_max
    # is given explicitly
    if N_max is None:
        N_total = max(sum(cfg) for cfg in n0_list)
    else:
        N_total = N_max

    # Use the first configuration for the single-trajectory methods
    n0_single = n0_list[0]
    if len(n0_list) > 1:
        print(f"Note: {len(n0_list)} initial configurations provided. "
              f"SSA, MF, and Moments use {n0_single}; "
              f"FLCA and Flux use all {len(n0_list)} (uniform mixture).")

    # Build the forward generator and locate every initial state
    G, states, index = crn.build_G(N_total)
    G_t = G.T.tocsr()
    n0_idx_single = index[tuple(n0_single)]
    n0_idxs = [index[tuple(cfg)] for cfg in n0_list]

    # Automatic FLCA time step
    max_rate = -np.min(G.diagonal())
    dt = dt_override if dt_override else 0.99 / max_rate
    n_steps = int(t_max / dt)
    t_grid = np.linspace(0, t_max, n_steps + 1)
    print(f"Using dt = {dt:.4f} ({n_steps} steps) based on max rate = {max_rate:.2f}")

    data = {"crn":     crn,
            "n0":      n0_list if len(n0_list) > 1 else n0_single,
            "t_max":   t_max,
            "N_total": N_total,
            "n_ssa":   n_ssa,
            "dt":      dt,
            "t_grid":  t_grid,}

    if "MF" in methods:
        data["mf_res"] = run_mf(crn, n0_single, t_max, t_grid, N_total)
    if "FLCA" in methods:
        data["ca_res"] = run_flca(crn, G, states, n0_idxs, t_max, dt, N_total)
    if "Flux" in methods:
        data["flux_res"] = run_flux(crn, G, states, n0_idxs, t_max, dt, N_total)
    if "SSA" in methods:
        data["ssa_res"] = run_ssa(crn, G_t, states, index, n0_idx_single,
                                  t_max, n_ssa, rng_seed, t_grid)
    if "Moments" in methods:
        data["mom_res"] = run_moments(crn, n0_single, t_max, t_grid, moment=moment)

    return data