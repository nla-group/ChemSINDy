"""
M1_chemsindy.py

Benchmark for ChemSINDy on the M1 mechanism.

For each trial and noise level:

  1. Load the multi-experiment benchmark data.
  2. Train ChemSINDy on the selected number of training experiments using
     the data-driven STLS threshold and data-driven Kirchhoff penalty grid.
  3. Evaluate the recovered coefficient matrices by:
       - relative error against ground-truth C_true,
       - support mismatch against ground-truth C_true,
       - held-out prediction error on the final experiment.

The final experiment is not used during recovery.

The script also stores the elapsed computation time for each trial.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

CHEMSINDY_DIR = Path(__file__).resolve().parents[2]
if str(CHEMSINDY_DIR) not in sys.path:
    sys.path.insert(0, str(CHEMSINDY_DIR))

from chemsindy import (
    chemsindy_recover,
    support_mismatch,
    select_experiments,
)

DEFAULT_BASE_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parent / "results" / "chemsindy_train30"
)

def load_trial(model, trial_idx, base_dir, noise_key):
    """
    Load one generated benchmark trial.

    Parameters
    ----------
    model : str
        Model name.
    trial_idx : int
        Trial index.
    base_dir : str or Path
        Base directory containing model folders.
    noise_key : str
        One of 'X_0g', 'X_2_5pct', 'X_5pct'.

    Returns
    -------
    species : list of str
        Species labels.
    t_eval : ndarray
        Time grid.
    X : ndarray, shape (M, W*npts)
        Multi-experiment noisy data.
    C_true : ndarray, shape (M, N)
        Ground-truth coefficient matrix in dictionary order.
    initial_conditions : ndarray, shape (M, W)
        Initial condition for every experiment.
    X_true : ndarray, shape (M, W*npts)
        Multi-experiment noiseless data.
    """
    path = Path(base_dir) / model / f"trial_{trial_idx:04d}.npz"
    data = np.load(path, allow_pickle=False)

    species = [str(s) for s in data["species"]]
    t_eval = data["t_eval"]
    X = data[noise_key]
    C_true = data["C_true"]
    initial_conditions = data["initial_conditions"]
    X_true = data["X_true"]

    return species, t_eval, X, C_true, initial_conditions, X_true


def simulate_from_C(C, species, dict_labels, x0, t_eval):
    """
    Integrate the ODE dx/dt = C d(x) starting from x0.

    Parameters
    ----------
    C : ndarray, shape (M, N)
        Coefficient matrix in dictionary order.
    species : list of str
        Species labels.
    dict_labels : list of str
        Dictionary labels in the same order as C columns.
    x0 : ndarray, shape (M,)
        Initial condition.
    t_eval : ndarray, shape (npts,)
        Time grid.

    Returns
    -------
    ndarray, shape (M, npts)
        Simulated trajectory.
    """
    M = len(species)
    N = len(dict_labels)

    def rhs(t, x):
        d = np.ones(N, dtype=float)
        for j, label in enumerate(dict_labels):
            val = 1.0
            for term in label.split("*"):
                term = term.strip()
                if term == "0":
                    continue
                idx = species.index(term)
                val *= x[idx]
            d[j] = val
        return C @ d

    sol = solve_ivp(
        rhs,
        (t_eval[0], t_eval[-1]),
        x0,
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
    )
    return sol.y


def compute_metrics(C_rec, C_true):
    """
    Compute relative coefficient error and support mismatch.

    Parameters
    ----------
    C_rec : ndarray
        Recovered coefficient matrix.
    C_true : ndarray
        Ground-truth coefficient matrix.

    Returns
    -------
    rel_coeff_error : float
        Relative Frobenius error between C_rec and C_true.
    support_mismatch : int
        Number of entries whose zero/nonzero status differs.
    """
    denom = np.linalg.norm(C_true, "fro")
    rel_err = (
        np.linalg.norm(C_rec - C_true, "fro") / denom
        if denom > 0 else np.nan
    )

    supp_mismatch = support_mismatch(C_rec, C_true)

    return float(rel_err), int(supp_mismatch)


def save_results(out_path, result_dict, metrics):
    """
    Save recovery results and comprehensive metrics to a compressed .npz file.

    Parameters
    ----------
    out_path : str or Path
        Output filename.
    result_dict : dict
        Result returned by chemsindy_recover.
    metrics : dict
        Additional metrics to store.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "C_stls": result_dict["C_stls"],
        "C_graph": result_dict["C_graph"],
        "Q_cand": result_dict["Q_cand"],
        "K_hat": result_dict["K_hat"],
        "tau_hat": result_dict["tau_hat"],
        "lambda_hat": result_dict["lambda_hat"],
        "candidate_labels": np.array(result_dict["candidate_labels"], dtype=str),
        "dict_labels": np.array(result_dict["dict_labels"], dtype=str),
        "validation_valid": result_dict["validation"][0],
        "tau_errors": result_dict["tau_errors"],
        "lambda_errors": result_dict["lambda_errors"],
    }

    save_dict.update(metrics)

    np.savez_compressed(out_path, **save_dict)
    print(f"Saved results to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run final ChemSINDy benchmark for M1."
    )
    parser.add_argument("--model", type=str, default="M1")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--start", type=int, default=None,
                        help="If given, start trial index for batch mode.")
    parser.add_argument("--trials", type=int, default=1,
                        help="Number of trials to process when --start is given.")
    parser.add_argument("--noise", type=str, default="X_0g",
                        choices=["X_0g", "X_2_5pct", "X_5pct"])
    parser.add_argument("--method", type=str, default="int",
                        choices=["int", "dif"])
    parser.add_argument("--base_dir", type=str, default=str(DEFAULT_BASE_DIR))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--train_exps", type=int, default=31,
                        help="Number of experiments used for training. Default: all except the last.")
    args = parser.parse_args()

    trial_indices = []
    if args.start is not None:
        trial_indices = list(range(args.start, args.start + args.trials))
    else:
        trial_indices = [args.trial]

    tau_grid = np.logspace(np.log10(5.0e-2), np.log10(1.0e1), 30)

    for trial_idx in trial_indices:
        print(f"\nProcessing trial {trial_idx}, noise={args.noise}, method={args.method}")

        species, t_eval, X_all, C_true, ic_all, X_true_all = load_trial(
            args.model,
            trial_idx,
            args.base_dir,
            args.noise,
        )

        npts = len(t_eval)
        n_exp = ic_all.shape[1]

        if args.train_exps is not None:
            if args.train_exps >= n_exp:
                raise ValueError("train_exps must be smaller than total experiments")
            train_exp_idx = list(range(args.train_exps))
        else:
            train_exp_idx = list(range(n_exp - 1))

        test_idx = n_exp - 1  # always use the final experiment as held-out test

        X_train = select_experiments(X_all, npts, train_exp_idx)

        start_time = time.time()

        result = chemsindy_recover(
            X_train,
            t_eval,
            species,
            tau_grid=tau_grid,
            lambda_grid=None,
            n_points=30, 
            epsilon_Lambda=1e-12, 
            epsilon_lambda=2,
            method=args.method,
            verbose=args.verbose,
        )

        elapsed = time.time() - start_time

        # Ground-truth test data
        test_ic = ic_all[:, test_idx]
        test_true = X_true_all[:, test_idx * npts: (test_idx + 1) * npts]

        # Simulate test trajectory using recovered C_stls and C_graph
        test_pred_stls = simulate_from_C(
            result["C_stls"],
            species,
            result["dict_labels"],
            test_ic,
            t_eval,
        )
        test_pred_graph = simulate_from_C(
            result["C_graph"],
            species,
            result["dict_labels"],
            test_ic,
            t_eval,
        )

        test_mae_stls = np.mean(np.abs(test_pred_stls - test_true))
        test_mse_stls = np.mean((test_pred_stls - test_true) ** 2)
        test_mae_graph = np.mean(np.abs(test_pred_graph - test_true))
        test_mse_graph = np.mean((test_pred_graph - test_true) ** 2)

        rel_err_stls, supp_stls = compute_metrics(result["C_stls"], C_true)
        rel_err_graph, supp_graph = compute_metrics(result["C_graph"], C_true)

        metrics = {
            "test_ic": test_ic,
            "test_true": test_true,
            "test_pred_stls": test_pred_stls,
            "test_pred_graph": test_pred_graph,
            "test_mae_stls": test_mae_stls,
            "test_mse_stls": test_mse_stls,
            "test_mae_graph": test_mae_graph,
            "test_mse_graph": test_mse_graph,
            "rel_err_stls": rel_err_stls,
            "supp_stls": supp_stls,
            "rel_err_graph": rel_err_graph,
            "supp_graph": supp_graph,
            "trial_idx": trial_idx,
            "noise": args.noise,
            "method": args.method,
            "train_exp_idx": np.array(train_exp_idx),
            "test_idx": test_idx,
            "elapsed": elapsed,
        }

        out_path = (
            Path(args.out_dir)
            / args.model
            / f"trial_{trial_idx:04d}"
            / f"recovery_{args.noise}_{args.method}.npz"
        )
        save_results(out_path, result, metrics)

        print(
            f"  tau_hat         = {result['tau_hat']:.3e}\n"
            f"  lambda_hat      = {result['lambda_hat']:.3e}\n"
            f"  rel err stls    = {rel_err_stls:.3e}\n"
            f"  rel err graph   = {rel_err_graph:.3e}\n"
            f"  test MAE stls   = {test_mae_stls:.3e}\n"
            f"  test MAE graph  = {test_mae_graph:.3e}\n"
            f"  elapsed         = {elapsed:.3f} s"
        )


if __name__ == "__main__":
    main()