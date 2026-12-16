# Ghost migration + ZI size change test on ZI
'''
momentsLD on ZI with the ghost-migration model, plus one size change in ZI.

Model (6 parameters, in models.py):
    ZI has size N_ANC until T_change generations ago, then N_recent until today.
    T_split generations ago, a ghost population of size N_ghost splits off from ZI.
    From then until today, a fraction m of ZI's genes each generation come from the
    ghost (one-way, ghost -> ZI). The size change can be before or after the split.

It contains both earlier models:
    N_recent = N_ANC (no size change)  ->  ghost migration   (ghost_migration_test.py)
    m tiny (no ghost)                  ->  size change       (size_change_test.py)
so its best logL should be at least as good as both of theirs.

These will be the steps:
    1. Optimize the 6 parameters with the pipeline's momentsLD optimizer, several random starts.
    2. Save the fit to results/ghost_size_change/ld_fit/fit.pkl, compared with the other models.
    3. Plot the best fit against the ZI data, alone, then with the ghost-migration and
       size-change best fits.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import multiprocessing as mp
import os
from typing import Dict

os.environ.setdefault("OMP_NUM_THREADS", "1")     # one thread per run; runs go in parallel

import numpy as np

from ld_data import (
    load_ld_data, ld_curve, fit_once, random_start,
    EMPIRICAL_LD, RESULTS_DIR, OPT_ALGORITHM, OPT_MAXEVAL,
    fit_dir, save_fit, load_fit,
)
from models import MODELS
from plotting import plot_curves_vs_data, ORANGE, BLUE

MODEL_NAME = "ghost_size_change"
model, PARAM_NAMES = MODELS[MODEL_NAME]   # ["N_ANC", "N_recent", "T_change", "N_ghost", "T_split", "m"]
OUT_DIR = fit_dir(MODEL_NAME, "ld_fit")
COLOR = "#1a7f6e"                         # this model in the plots (ghost migration is blue, size change orange)

# Same ranges as the ghost-migration fit, plus the size change. N_recent can go down
# to 100, so the size change can be a contraction as well as an expansion.
BOUNDS = {
    "N_ANC":    (100, 3_000_000),
    "N_recent": (100, 3_000_000),
    "T_change": (10, 1_000_000),      # generations ago
    "N_ghost":  (100, 3_000_000),
    "T_split":  (100, 10_000_000),    # generations ago
    "m":        (1e-8, 1e-4),          # fraction of ZI's genes from the ghost, per generation
}

data = load_ld_data()
r_bins, r_mids, mv = data["r_bins"], data["r_mids"], data["mv"]

# Step 1: Optimize (pipeline's optimize_parameters, through fit_once in ld_data.py)
N_RESTARTS = 50
N_WORKERS = 10
rng = np.random.default_rng(42)
starts = [random_start(BOUNDS, rng) for _ in range(N_RESTARTS)]


def one_run(i: int) -> Dict:
    params, ll, status = fit_once(model, PARAM_NAMES, starts[i], BOUNDS, mv, r_bins)
    return {"run": i, "start": starts[i], "params": params, "logL": ll, "status": status}


def fmt(p: Dict) -> str:
    return (f"N_ANC = {p['N_ANC']:10,.0f}  N_recent = {p['N_recent']:10,.0f}  T_change = {p['T_change']:9,.0f}  "
            f"N_ghost = {p['N_ghost']:10,.0f}  T_split = {p['T_split']:11,.0f}  m = {p['m']:.2e}")


with mp.get_context("fork").Pool(N_WORKERS) as pool:
    runs = pool.map(one_run, range(N_RESTARTS))

print("\nAll runs, best first:")
for r in sorted(runs, key=lambda r: -r["logL"] if np.isfinite(r["logL"]) else np.inf):
    print(f"  run {r['run']:2d}: {fmt(r['params'])}   logL = {r['logL']:,.2f}")

best_run = max((r for r in runs if np.isfinite(r["logL"])), key=lambda r: r["logL"])   # nan = moments failed
best = best_run["params"]
at_bound = [p for p in PARAM_NAMES
            if min(abs(np.log10(best[p]) - np.log10(b)) for b in BOUNDS[p]) < 1e-3]
print(f"\nBest fit: {fmt(best)}   logL = {best_run['logL']:,.2f}")
print(f"  ZI size change: x{best['N_recent'] / best['N_ANC']:.3g} "
      f"({'expansion' if best['N_recent'] > best['N_ANC'] else 'contraction'}) {best['T_change']:,.0f} generations ago")
print(f"  scaled migration 2 * N_recent * m = {2 * best['N_recent'] * best['m']:.3g} migrant copies per generation (today)")
if at_bound:
    print(f"  at the edge of its search range: {', '.join(at_bound)}")

# Step 2: Save, compared with the other models
others = {}
for name in ("ghost_migration", "size_change", "constant_size"):
    f = RESULTS_DIR / name / "ld_fit" / "fit.pkl"
    if f.exists():
        o = load_fit(f)
        others[name] = {"best_params": o["best_params"], "best_logL": o["best_logL"],
                        "n_params": o["n_params"], "logL_gain": best_run["logL"] - o["best_logL"]}
        print(f"vs {name}: logL {o['best_logL']:,.2f}, this model better by "
              f"{best_run['logL'] - o['best_logL']:,.2f} with {len(PARAM_NAMES) - o['n_params']} more parameters")

save_fit({
    "model": MODEL_NAME,
    "empirical_ld": str(EMPIRICAL_LD),
    "r_bins": [float(x) for x in r_bins],
    "bounds": {n: list(b) for n, b in BOUNDS.items()},
    "optimizer": {"algorithm": OPT_ALGORITHM, "maxeval": OPT_MAXEVAL, "n_restarts": N_RESTARTS},
    "best_run": best_run,
    "best_params": best,
    "best_logL": best_run["logL"],
    "at_bound": at_bound,
    "n_params": len(PARAM_NAMES),
    "comparison": others,
    "runs": runs,
}, OUT_DIR / "fit.pkl")

# Step 3: Best fit vs. the data, alone, then with the two models it contains
label = f"ghost + size change, best fit (logL = {best_run['logL']:,.1f})"
title = f"ZI LD decay: best-fit ghost + size-change model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})"
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"],
    curves={label: ld_curve(model, best, r_bins)},
    title=title, out_png=OUT_DIR / "best_fit_ld_only.png", colors=[COLOR],
)
curves, colors = {label: ld_curve(model, best, r_bins)}, [COLOR]
for name, color in (("ghost_migration", BLUE), ("size_change", ORANGE)):
    if name in others:
        fn, _ = MODELS[name]
        curves[f"{name.replace('_', ' ')}, best fit (logL = {others[name]['best_logL']:,.1f})"] = \
            ld_curve(fn, others[name]["best_params"], r_bins)
        colors.append(color)
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"], curves=curves,
    title=title, out_png=OUT_DIR / "best_fit_ld.png", colors=colors,
)
