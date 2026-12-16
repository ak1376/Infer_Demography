"""
Step 5 of the simulation study: collect one dataset's restarts for one method into
<dataset folder>/<ld_fit | sfs_fit_proj<n>>/fit.pkl:

  best_params, best_logL     the best restart (runs with logL NaN are skipped)
  top_k                      the top_k restarts, best first
  at_bound                   parameters of the best fit within 0.1% (log scale) of a bound,
                             e.g. {"N_recent": "upper"}
  derived                    T_pulse of the best fit
  n_runs, n_finite, n_stopped_at_time_limit, runs (all of them)

Usage: python fit_aggregate.py --dataset real --method ld
"""
import argparse
import math

import numpy as np

from models import MODELS, pulse_time_from_w
from sims_common import load_config, dataset_dir, fit_kind, model_bounds, save_pkl, load_pkl


def bound_hits(params, bounds, tol=1e-3):
    """{name: "lower" | "upper"} for parameters within tol (fraction of the log10 range) of a bound."""
    out = {}
    for n, (lo, hi) in bounds.items():
        x, a, b = np.log10(params[n]), np.log10(lo), np.log10(hi)
        if x - a <= tol * (b - a):
            out[n] = "lower"
        elif b - x <= tol * (b - a):
            out[n] = "upper"
    return out


def derived(params):
    if "w" in params:
        return {"T_pulse": pulse_time_from_w(params["w"], params["T_split"])}
    if "u" in params:
        return {"T_pulse": params["u"] * params["T_split"]}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=["ld", "sfs"])
    a = ap.parse_args()

    cfg = load_config()
    _, names = MODELS[cfg["model"]]
    bounds = model_bounds(cfg, names, with_misid=(a.method == "sfs"))
    fdir = dataset_dir(cfg, a.dataset) / fit_kind(cfg, a.method)
    runs = [load_pkl(fdir / "runs" / f"run_{k}.pkl") for k in range(int(cfg["n_restarts"]))]
    good = sorted((r for r in runs if not math.isnan(r["logL"])), key=lambda r: -r["logL"])
    if not good:
        raise SystemExit(f"{fdir}: every restart gave logL NaN")
    best = good[0]
    fit = {
        "model": cfg["model"], "dataset": a.dataset, "method": a.method, "bounds": bounds,
        "best_params": best["params"], "best_logL": best["logL"], "best_run": best["run"],
        "at_bound": bound_hits(best["params"], bounds), "derived": derived(best["params"]),
        "top_k": [{"run": r["run"], "logL": r["logL"], "params": r["params"],
                   "derived": derived(r["params"])} for r in good[: int(cfg["top_k"])]],
        "n_runs": len(runs), "n_finite": len(good),
        "n_stopped_at_time_limit": sum(bool(r.get("stopped_at_time_limit")) for r in runs),
        "runs": runs,
    }
    save_pkl(fit, fdir / "fit.pkl")
    print(f"{a.dataset} {a.method}: best logL {best['logL']:.2f} (run {best['run']}), "
          f"{len(good)}/{len(runs)} finite, at bound: {fit['at_bound'] or 'none'} -> {fdir / 'fit.pkl'}")


if __name__ == "__main__":
    main()
