# Recent size change test on ZI
'''
This script does Moments-LD on a one-size-change model with ZI data. There is a
single population that was N_ANC flies until T_change generations ago, and has
been N_recent flies since then.

N_recent is free to be smaller (a contraction) or bigger (an expansion) than N_ANC,
so the fit tells us which one ZI looks like, instead of assuming it.

Parameters: N_ANC, N_recent, T_change (generations ago).

These will be the steps:
    1. Specify the size-change model
    2. Plot a few example LD curves under the model against the ZI data, to get a feel for it
    3. Optimize the three parameters with the pipeline's momentsLD optimizer
    4. Save the likelihood and best parameters, and compare against the constant-size model
    5. Plot the best fit (and the constant-size best fit) against the ZI data

The ZI data, r bins and likelihood come from ld_data.py, the same as the
constant-size script, so the two log-likelihoods can be compared.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker (the runs go in parallel)

import json
import multiprocessing as mp
from typing import Dict, Optional

import demes
import numpy as np

from ld_data import (
    load_ld_data, ld_curve, fit_once, random_start,
    EMPIRICAL_LD, RESULTS_DIR, OPT_ALGORITHM, OPT_MAXEVAL,
    fit_dir, save_fit, load_fit,
)
from plotting import plot_curves_vs_data

# Every output of this script goes in results/size_change/ld_fit/
OUT_DIR = fit_dir("size_change", "ld_fit")


# Step 1: Specify the size-change model
def size_change_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """N_ANC flies until T_change generations ago, then N_recent flies up to today."""
    b = demes.Builder()
    b.add_deme(
        "ZI",
        epochs=[
            dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
            dict(start_size=float(sampled["N_recent"]), end_time=0),
        ],
    )
    return b.resolve()

# Keep the name N_ANC for the old size: the pipeline's compute_theoretical_ld uses
# the parameter called N_ANC to scale recombination (rho = 4 * N_ANC * r).
PARAM_NAMES = ["N_ANC", "N_recent", "T_change"]
BOUNDS = {
    "N_ANC":    (100, 3_000_000),       # lower limit was 3,162; the first fit hit it
    "N_recent": (3162, 3_000_000),
    "T_change": (10, 1_000_000),      # generations ago
}


# Step 2: A few example curves under the model, against the ZI data.
data = load_ld_data()
r_bins, r_mids, mv = data["r_bins"], data["r_mids"], data["mv"]

examples = {
    "no change (always 1,000,000)":
        {"N_ANC": 1e6, "N_recent": 1e6, "T_change": 1e3},
    "10x contraction (1,000,000 → 100,000), 1,000 generations ago":
        {"N_ANC": 1e6, "N_recent": 1e5, "T_change": 1e3},
    "10x contraction, 10,000 generations ago":
        {"N_ANC": 1e6, "N_recent": 1e5, "T_change": 1e4},
    "10x contraction, 100,000 generations ago":
        {"N_ANC": 1e6, "N_recent": 1e5, "T_change": 1e5},
}
plot_curves_vs_data(
    r_mids=r_mids,
    emp=data["emp"],
    emp_se=data["emp_se"],
    curves={label: ld_curve(size_change_model, p, r_bins) for label, p in examples.items()},
    title="Example curves under the size-change model vs. ZI data",
    out_png=OUT_DIR / "examples.png",
    colors=["#8a8a8a", "#84b9f3", "#2370cd", "#0e3d7e"],
)


# Step 3: Optimize the three parameters with the pipeline's momentsLD optimizer
# (optimize_parameters, called through fit_once in ld_data.py).
# Each run starts from a random point; with 3 parameters the optimizer can get
# stuck, so we use several runs and keep the best.
N_RESTARTS = 20       # independent runs from random starting points
N_WORKERS = 10        # runs done at the same time (each takes ~1 min)
rng = np.random.default_rng(42)
starts = [random_start(BOUNDS, rng) for _ in range(N_RESTARTS)]


def one_run(i: int) -> Dict:
    params, ll, status = fit_once(size_change_model, PARAM_NAMES, starts[i], BOUNDS, mv, r_bins)
    return {"run": i, "start": starts[i], "params": params, "logL": ll, "status": status}


with mp.get_context("fork").Pool(N_WORKERS) as pool:
    runs = pool.map(one_run, range(N_RESTARTS))

print("\nAll runs, best first:")
for r in sorted(runs, key=lambda r: -r["logL"]):
    p = r["params"]
    print(f"  run {r['run']:2d}: N_ANC = {p['N_ANC']:11,.0f}  N_recent = {p['N_recent']:11,.0f}  "
          f"T_change = {p['T_change']:9,.0f}   logL = {r['logL']:,.2f}")

best_run = max(runs, key=lambda r: r["logL"])
best = best_run["params"]
fold = best["N_ANC"] / best["N_recent"]
if fold > 1:
    direction = f"contraction: {fold:.2f}x smaller"
else:
    direction = f"expansion: {1 / fold:.2f}x bigger"
print(f"\nBest fit: N_ANC = {best['N_ANC']:,.0f} -> N_recent = {best['N_recent']:,.0f} "
      f"({direction}), {best['T_change']:,.0f} generations ago.   logL = {best_run['logL']:,.2f}")


# Step 4: Save the fit, and compare with the constant-size model.
const_pkl = RESULTS_DIR / "constant_size" / "ld_fit" / "fit.pkl"
const = load_fit(const_pkl) if const_pkl.exists() else None
comparison = None
if const is not None:
    gain = best_run["logL"] - const["best_logL"]
    comparison = {
        "constant_size_fit": str(const_pkl),
        "constant_size_logL": const["best_logL"],
        "logL_gain": gain,
        "extra_params": len(PARAM_NAMES) - const["n_params"],
    }
    print(f"Constant size: logL = {const['best_logL']:,.2f}.  "
          f"Size change is better by {gain:,.2f} with {comparison['extra_params']} more parameters.")

fit = {
    "model": "size_change",
    "empirical_ld": str(EMPIRICAL_LD),
    "r_bins": [float(x) for x in r_bins],
    "bounds": {n: list(b) for n, b in BOUNDS.items()},
    "optimizer": {"algorithm": OPT_ALGORITHM, "maxeval": OPT_MAXEVAL, "n_restarts": N_RESTARTS},
    "best_run": best_run,   # which run won: run number, start, final parameters, logL, optimizer status
    "best_params": best,
    "best_logL": best_run["logL"],
    "direction": direction,
    "n_params": len(PARAM_NAMES),
    "comparison": comparison,
    "runs": runs,
}
save_fit(fit, OUT_DIR / "fit.pkl")


# Step 5: Best fit against the ZI data, with the constant-size best fit for comparison.
# (Constant size = this model with N_recent equal to N_ANC, so the same function draws it.)
curves = {
    f"recent size change, best fit (logL = {best_run['logL']:,.1f})":
        ld_curve(size_change_model, best, r_bins),
}
if const is not None:
    N_const = const["best_params"]["N_ANC"]
    curves[f"constant size, best fit (logL = {const['best_logL']:,.1f})"] = ld_curve(
        size_change_model, {"N_ANC": N_const, "N_recent": N_const, "T_change": 1e3}, r_bins)

plot_curves_vs_data(
    r_mids=r_mids,
    emp=data["emp"],
    emp_se=data["emp_se"],
    curves=curves,
    title=f"ZI LD decay: best-fit size-change model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})",
    out_png=OUT_DIR / "best_fit_ld.png",
    colors=["#e8590c", "#8a8a8a"],
)
