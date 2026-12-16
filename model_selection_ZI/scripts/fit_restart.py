"""
Step 4 of the simulation study: ONE optimizer restart of the model on one dataset.

  --dataset real      the ZI data (the same LD file and SFS as every earlier real fit)
  --dataset <i>       simulation i (results/<model>/sims/replicate_<i>/)
  --method ld         momentsLD fit to sigma_D^2 and sigma_Dz (the pipeline's optimizer,
                      the same r bins 1e-6 .. 1e-3 as the real fits)
  --method sfs        moments fit to the SFS projected to `projection`, plus p_misid
                      (sfs_data.fit_sfs, the same as sfs_fit.py); stops after
                      sfs_max_minutes and keeps its best point so far

The start is drawn like the simulations' parameters (log-uniform)
from a seed made of (seed, dataset, method, restart), so reruns start from the same point.
Writes <dataset folder>/<ld_fit | sfs_fit_proj<n>>/runs/run_<k>.pkl.

Usage: python fit_restart.py --dataset real --method ld --restart 0
"""
import argparse
import time

import numpy as np

from models import MODELS
from sims_common import (load_config, dataset_dir, fit_kind, replicate_dir, model_bounds,
                         draw, save_pkl, load_pkl)


def ld_data_for(cfg, dataset):
    from ld_data import load_ld_data, EMPIRICAL_LD
    path = EMPIRICAL_LD if dataset == "real" else replicate_dir(cfg, int(dataset)) / "ld" / "means.varcovs.diag.pkl"
    return load_ld_data(path=path)


def sfs_data_for(cfg, dataset):
    from sfs_data import load_sfs, MUTATION_RATE
    n = int(cfg["projection"])
    if dataset == "real":
        return load_sfs(n=n)
    d = load_pkl(replicate_dir(cfg, int(dataset)) / "sfs.pkl")
    if abs(d["mutation_rate"] - MUTATION_RATE) > 1e-15:
        raise ValueError(f"simulation used mutation rate {d['mutation_rate']}, the fits use {MUTATION_RATE}")
    obs = np.asarray(d["sfs"].data, dtype=float)
    return {"sfs": d["sfs"], "obs": obs, "n": len(obs) - 1, "L": float(d["sequence_length"]),
            "cfg": {"mutation_rate": MUTATION_RATE, "sequence_length": float(d["sequence_length"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help='"real" or a simulation index')
    ap.add_argument("--method", required=True, choices=["ld", "sfs"])
    ap.add_argument("--restart", type=int, required=True)
    a = ap.parse_args()

    cfg = load_config()
    model, names = MODELS[cfg["model"]]
    bounds = model_bounds(cfg, names, with_misid=(a.method == "sfs"))
    ds_code = -1 if a.dataset == "real" else int(a.dataset)
    rng = np.random.default_rng([int(cfg["seed"]), 2, ds_code + 1, {"ld": 0, "sfs": 1}[a.method], a.restart])
    start = draw(bounds, cfg.get("uniform", []), rng)

    t0 = time.time()
    if a.method == "ld":
        from ld_data import fit_once
        data = ld_data_for(cfg, a.dataset)
        params, ll, status = fit_once(model, names, start, bounds, data["mv"], data["r_bins"])
        extra = {"status": status}
    else:
        from sfs_data import fit_sfs
        data = sfs_data_for(cfg, a.dataset)
        maxtime = 60.0 * float(cfg["sfs_max_minutes"])
        params, ll = fit_sfs(cfg["model"], start, bounds, data, maxtime=maxtime)
        extra = {"stopped_at_time_limit": bool(time.time() - t0 >= maxtime)}
    seconds = time.time() - t0

    out = dataset_dir(cfg, a.dataset) / fit_kind(cfg, a.method) / "runs" / f"run_{a.restart}.pkl"
    save_pkl({"run": a.restart, "start": start, "params": params,
              "logL": float(ll) if np.isfinite(ll) else float("nan"),
              "seconds": seconds, **extra}, out)
    print(f"{a.dataset} {a.method} restart {a.restart}: logL {ll:.2f} in {seconds / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
