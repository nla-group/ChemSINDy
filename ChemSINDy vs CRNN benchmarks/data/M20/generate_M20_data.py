"""
generate_M20_data.py

Generate M20 benchmark datasets with crnsim package.

Trajectory parameters:

  - rate constants: log-uniform(1e-1, 1e1)
  - 30 experiments per set of rate constants
  - randomised initial conditions with varying mass totals
  - adaptive final time based on the slowest rate
  - noiseless data, and multiplicative 2.5% and 5% Gaussian noise

The output is written directly into data/M20:

    trial_0000.npz
    trial_0000_julia.npz
    trial_0001.npz
    trial_0001_julia.npz
    ...

Noise keys use underscores:

  X_0g
  X_2_5pct
  X_5pct
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

DATA_DIR = Path(__file__).resolve().parent.parent
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from crnsim import CRN


SPECIES = ["A", "P", "cat", "catA", "catI", "catAI"]


def log_uniform(rng, low, high, size=None):
    return 10.0 ** rng.uniform(np.log10(low), np.log10(high), size=size)


def generate_ics(rng, n_exps):
    """
    Generate randomised M20 initial conditions for a single trial.

    All species concentrations are drawn independently from a uniform
    distribution on [0,1] and then rescaled by a random total-mass factor
    drawn from [0.5, 2.0]. In approximately half of the experiments,
    catA(0) is set to zero to mimic a common experimental setup; in the
    remainder it is left at its sampled value.

    This design provides variation in both M20 conservation laws across
    experiments, which is necessary for dictionary identifiability.

    Returns
    -------
    ics : ndarray, shape (n_exps, 6)
    """
    ics = rng.uniform(0.0, 1.0, size=(n_exps, 6))

    scale = rng.uniform(0.5, 2.0, size=(n_exps, 1))
    ics *= scale

    zero_catA = rng.random(n_exps) < 0.5
    ics[zero_catA, 3] = 0.0

    return ics


def choose_tmax(rates, t_min=5.0, t_max=200.0):
    """
    Choose a simulation horizon based on the sampled rate constants.

    The default final time is two characteristic timescales of the
    slowest rate, clipped to [t_min, t_max].
    """
    slowest_rate = np.min(np.abs(rates))
    return float(np.clip(2.0 / slowest_rate, t_min, t_max))


def build_crn(rates):
    k1, k_1, k2, k_2, k_I, k_AI = rates

    reactions = [
        ("A + cat", "catA", k1),
        ("catA", "A + cat", k_1),
        ("catA", "P + cat", k2),
        ("P + cat", "catA", k_2),
        ("cat", "catI", k_I),
        ("catA", "catAI", k_AI),
    ]

    return CRN(SPECIES, reactions)


def simulate_trajectory(crn, x0, t_eval):
    """
    Simulate one deterministic M20 trajectory using crnsim's macroscopic
    mean-field ODE at N=1.
    """
    def rhs(t, y):
        return crn.meanfield_rhs(y, N=1)

    sol = solve_ivp(
        rhs,
        (t_eval[0], t_eval[-1]),
        x0,
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-10,
    )

    if not sol.success:
        raise RuntimeError(f"Integration failed.\n{sol.message}")

    return sol.y


def add_additive_noise(X_true, noise_level, rng, floor=1e-6):
    """
    Add proportional Gaussian noise and clip to non-negative concentrations.

    Each entry is perturbed by zero-mean Gaussian noise with standard
    deviation proportional to its own magnitude, making the corruption
    relative rather than absolute. A small floor avoids zero-noise at
    exactly zero concentrations, and clipping prevents negative values.
    """
    if noise_level == 0.0:
        return X_true.copy()

    std = noise_level * np.maximum(np.abs(X_true), floor)
    noise = rng.normal(0.0, std, size=X_true.shape)
    return np.maximum(X_true + noise, 0.0)


def dictionary_labels(species):
    """
    Build ChemSINDy dictionary labels: linear terms, then all quadratic terms.
    """
    M = len(species)
    labels = list(species)
    for i in range(M):
        for j in range(i + 1):
            labels.append(f"{species[i]}*{species[j]}")
    return labels


def label_to_counts(label, species_index):
    """
    Convert a dictionary label to a tuple of species counts.
    """
    counts = [0] * len(species_index)
    for term in label.split("*"):
        term = term.strip()
        if term == "0":
            continue
        if term in species_index:
            counts[species_index[term]] += 1
        else:
            raise ValueError(f"Unknown species in label {label!r}")
    return tuple(counts)


def reorder_C_to_dictionary(crn, species, dict_labels):
    """
    Reorder crn.CMatrix() from crnsim complex order to ChemSINDy dictionary order.
    """
    M = len(species)
    species_index = {s: i for i, s in enumerate(species)}

    count_to_col = {
        tuple(v): idx
        for idx, v in enumerate(crn.complex_vectors)
    }

    C = crn.CMatrix()
    C_reordered = np.zeros((M, len(dict_labels)))

    for j, label in enumerate(dict_labels):
        counts = label_to_counts(label, species_index)
        col = count_to_col[counts]
        C_reordered[:, j] = C[:, col]

    return C_reordered


def reorder_Q_to_dictionary(crn, species, dict_labels):
    """
    Reorder crn.QMatrix() from crnsim complex order to ChemSINDy dictionary order.
    """
    M = len(species)
    species_index = {s: i for i, s in enumerate(species)}

    count_to_col = {
        tuple(v): idx
        for idx, v in enumerate(crn.complex_vectors)
    }

    Q = crn.QMatrix()
    Q_reordered = np.zeros((M, len(dict_labels)), dtype=Q.dtype)

    for j, label in enumerate(dict_labels):
        counts = label_to_counts(label, species_index)
        col = count_to_col[counts]
        Q_reordered[:, j] = Q[:, col]

    return Q_reordered


def reorder_K_to_dictionary(crn, species, dict_labels):
    """
    Reorder crn.KMatrix() from crnsim complex order to ChemSINDy dictionary order.
    """
    species_index = {s: i for i, s in enumerate(species)}

    count_to_col = {
        tuple(v): idx
        for idx, v in enumerate(crn.complex_vectors)
    }

    K = crn.KMatrix()
    order = []

    for label in dict_labels:
        counts = label_to_counts(label, species_index)
        order.append(count_to_col[counts])

    return K[np.ix_(order, order)]


def generate_all(n_ks, n_exps, n_steps, k_bnds, base_dir, seed):
    k_bnds = np.array(k_bnds, dtype=float)

    out_dir = Path(base_dir) / "M20"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = dictionary_labels(SPECIES)

    for trial_idx in range(n_ks):
        trial_seed = seed * 100_000 + trial_idx
        rng = np.random.default_rng(trial_seed)
        noise_rng = np.random.default_rng(trial_seed + 1)

        k = log_uniform(
            rng,
            k_bnds[:, 0],
            k_bnds[:, 1],
            size=6,
        )
        k = np.round(k, 3)

        crn = build_crn(k)
        ics = generate_ics(rng, n_exps)

        t_max = choose_tmax(k)
        t_eval = np.linspace(0.0, t_max, n_steps)

        M = len(SPECIES)
        X_true = np.zeros((M, 0))
        x0_all = np.zeros((M, n_exps))

        for j in range(n_exps):
            x0 = ics[j]
            x0_all[:, j] = x0
            traj = simulate_trajectory(crn, x0, t_eval)
            X_true = np.hstack((X_true, traj))

        C_true = reorder_C_to_dictionary(crn, SPECIES, labels)
        Q_true = reorder_Q_to_dictionary(crn, SPECIES, labels)
        K_true = reorder_K_to_dictionary(crn, SPECIES, labels)

        X_0g = X_true.copy()
        X_2_5pct = add_additive_noise(X_true, 0.025, noise_rng)
        X_5pct = add_additive_noise(X_true, 0.05, noise_rng)

        filename = out_dir / f"trial_{trial_idx:04d}.npz"
        np.savez_compressed(
            filename,
            species=np.array(SPECIES, dtype=str),
            dictionary_order=np.array(labels, dtype=str),
            complex_order=np.array(labels, dtype=str),
            rates=k,
            t_eval=t_eval,
            initial_conditions=x0_all,
            X_true=X_true,
            X_0g=X_0g,
            X_2_5pct=X_2_5pct,
            X_5pct=X_5pct,
            C_true=C_true,
            Q_true=Q_true,
            K_true=K_true,
            trial_idx=trial_idx,
        )

        print(f"Saved {filename}")

        filename_julia = out_dir / f"trial_{trial_idx:04d}_julia.npz"
        np.savez_compressed(
            filename_julia,
            t_eval=t_eval,
            initial_conditions=x0_all,
            X_true=X_true,
            X_0g=X_0g,
            X_2_5pct=X_2_5pct,
            X_5pct=X_5pct,
        )
        print(f"Saved {filename_julia}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate M20 benchmark data with identifiability-aware trajectories."
    )
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--exps", type=int, default=30,
                        help="Number of experiments per set of rate constants")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--base_dir", type=str, default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    k_bounds = [
        [1.0e-1, 5.0e0],
        [1.0e-1, 5.0e0],
        [1.0e-1, 5.0e0],
        [1.0e-1, 5.0e0],
        [1.0e-1, 5.0e0],
        [1.0e-1, 5.0e0],
    ]

    generate_all(
        n_ks=args.trials,
        n_exps=args.exps,
        n_steps=args.steps,
        k_bnds=k_bounds,
        base_dir=args.base_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()