"""
    Data storage routines for CRNSim.
    Save and load simulation data dicts to and from compressed .npz files.
"""

import numpy as np
import pickle

def save_data(data, filename):
    """
    Save a simulation data dict to a compressed .npz file.

    Parameters
    ----------
    data : dict
        The data dict returned by sim_crn.
    filename : str
        The output filename (typically ending in '.npz').

    Returns
    -------
    None
    """
    serializable = {}
    for k, v in data.items():
        # Non-array objects (the CRN and the raw SSA paths) are stored
        # as pickled byte streams
        if k == "crn":
            serializable["crn_bytes"] = np.frombuffer(
                pickle.dumps(v), dtype=np.uint8
            )
        elif k == "ssa_res":
            serializable["ssa_res_bytes"] = np.frombuffer(
                pickle.dumps(v), dtype=np.uint8
            )
        # Nested dicts are flattened with a prefix so each array becomes
        # a top-level key in the .npz file
        elif k == "ca_res":
            serializable["ca_ca_1d"]  = v["ca_1d"]
            serializable["ca_mean"]   = v["mean"]
            serializable["ca_median"] = v["median"]
        elif k == "flux_res":
            serializable["flux_F_in"]  = v["F_in"]
            serializable["flux_F_out"] = v["F_out"]
        elif k == "mf_res":
            serializable["mf_t"]    = v["t"]
            serializable["mf_traj"] = v["traj"]
        elif k == "mom_res":
            serializable["mom_t"]    = v["t"]
            serializable["mom_traj"] = v["traj"]
        # Scalars and plain arrays are stored as-is
        else:
            serializable[k] = v
    np.savez_compressed(filename, **serializable)
    print(f"Saved to {filename}")


def load_data(filename):
    """
    Load a simulation data dict from a .npz file saved by save_data.

    Parameters
    ----------
    filename : str
        The input filename.

    Returns
    -------
    dict
        The reconstructed data dict, with the same structure as the one
        passed to save_data.
    """
    loaded = np.load(filename, allow_pickle=False)
    data = {}
    for k in loaded.files:
        # Pickled byte streams become the original Python objects
        if k == "crn_bytes":
            data["crn"] = pickle.loads(loaded[k].tobytes())
        elif k == "ssa_res_bytes":
            data["ssa_res"] = pickle.loads(loaded[k].tobytes())
        # Prefixed keys are reassembled into their nested dicts
        elif k == "ca_ca_1d":
            data.setdefault("ca_res", {})["ca_1d"] = loaded[k]
        elif k == "ca_mean":
            data.setdefault("ca_res", {})["mean"] = loaded[k]
        elif k == "ca_median":
            data.setdefault("ca_res", {})["median"] = loaded[k]
        elif k == "flux_F_in":
            data.setdefault("flux_res", {})["F_in"] = loaded[k]
        elif k == "flux_F_out":
            data.setdefault("flux_res", {})["F_out"] = loaded[k]
        elif k == "mf_t":
            data.setdefault("mf_res", {})["t"] = loaded[k]
        elif k == "mf_traj":
            data.setdefault("mf_res", {})["traj"] = loaded[k]
        elif k == "mom_t":
            data.setdefault("mom_res", {})["t"] = loaded[k]
        elif k == "mom_traj":
            data.setdefault("mom_res", {})["traj"] = loaded[k]
        # Scalars are unpacked; arrays are kept as-is
        else:
            data[k] = loaded[k].item() if loaded[k].ndim == 0 else loaded[k]
    return data