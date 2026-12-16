# Ghost pulse + continuous migration + ZI size change test on ZI
'''
momentsLD on ZI with the ghost pulse + size-change model, plus continuous migration
from the ghost.

Model (8 parameters, in models.py):
    ZI has size N_ANC until T_change generations ago, then N_recent until today.
    T_split generations ago, a ghost population of size N_ghost splits off from ZI.
    At one moment, T_pulse = u * T_split generations ago, a fraction f of ZI's genes are
    replaced by ghost genes (ghost -> ZI). On top of the pulse, from the split until
    today a fraction m of ZI's genes each generation come from the ghost.

u is a number from 0 to 1: how far back from today toward the split the pulse is
(u = 0.5: halfway). Fitting u instead of T_pulse keeps the pulse after the split, so
the optimizer can't try a pulse from a ghost that doesn't exist yet. T_pulse is
reported after the fit.

It contains the ghost pulse + size-change model (ghost_pulse_size_change_test.py):
m at its lower edge (1e-8) means essentially no migration, so its best logL should
be at least as good. Why add migration: in every pulse fit the farthest sigma_Dz
bins came out too low, and only continuous migration fit them.

These will be the steps:
    1. Optimize the 8 parameters with the pipeline's momentsLD optimizer, several random starts.
    2. Save the fit to results/ghost_pulse_mig_size_change/ld_fit/fit.pkl, compared with the other models.
    3. Plot the best fit against the ZI data, alone, then with the ghost pulse +
       size-change and ghost migration + size-change best fits.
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
from plotting import plot_curves_vs_data, BLUE

MODEL_NAME = "ghost_pulse_mig_size_change"
model, PARAM_NAMES = MODELS[MODEL_NAME]   # [..., "u", "f", "m"]
OUT_DIR = fit_dir(MODEL_NAME, "ld_fit")
COLOR = "#d35400"                         # this model in the plots
OTHER_COLORS = {"ghost_pulse_size_change": "#c0392b", "ghost_size_change": "#1a7f6e"}

# The same ranges as the ghost pulse + size-change fit, plus m with the same range
# as the ghost-migration fits.
BOUNDS = {
    "N_ANC":    (100, 3_000_000),
    "N_recent": (100, 3_000_000),
    "T_change": (10, 1_000_000),      # generations ago
    "N_ghost": (100, 3_000_000),
    "T_split": (100, 10_000_000),     # generations ago
    "u":       (0.001, 0.999),        # pulse time as a fraction of T_split
    "f":       (1e-4, 0.95),          # fraction of ZI's genes from the ghost in the pulse
    "m":       (1e-8, 1e-4),          # fraction of ZI's genes from the ghost, per generation
}

data = load_ld_data()
r_bins, r_mids, mv = data["r_bins"], data["r_mids"], data["mv"]

# Step 1: Optimize (pipeline's optimize_parameters, through fit_once in ld_data.py)
N_RESTARTS = 50
N_WORKERS = 40                    # restarts run side by side (cores); 8 parameters is slow
rng = np.random.default_rng(42)
starts = [random_start(BOUNDS, rng) for _ in range(N_RESTARTS)]


def one_run(i: int) -> Dict:
    params, ll, status = fit_once(model, PARAM_NAMES, starts[i], BOUNDS, mv, r_bins)
    return {"run": i, "start": starts[i], "params": params, "logL": ll, "status": status}


def fmt(p: Dict) -> str:
    return (f"N_ANC = {p['N_ANC']:10,.0f}  N_recent = {p['N_recent']:10,.0f}  T_change = {p['T_change']:9,.0f}  "
            f"N_ghost = {p['N_ghost']:10,.0f}  T_split = {p['T_split']:11,.0f}  "
            f"T_pulse = {p['u'] * p['T_split']:10,.0f} (u = {p['u']:.3f})  f = {p['f']:.3f}  m = {p['m']:.2e}")


def is_finite(r: Dict) -> bool:
    return bool(np.isfinite(r["logL"]))


runs = []
print(f"{N_RESTARTS} random starts, {N_WORKERS} at a time; each run printed when it finishes:", flush=True)
with mp.get_context("fork").Pool(N_WORKERS) as pool:
    for r in pool.imap_unordered(one_run, range(N_RESTARTS)):
        runs.append(r)
        print(f"  [{len(runs):2d}/{N_RESTARTS}] run {r['run']:2d}: logL = {r['logL']:,.2f}", flush=True)
runs.sort(key=lambda r: r["run"])

print("\nAll runs, best first:")
for r in sorted(runs, key=lambda r: -r["logL"] if is_finite(r) else np.inf):
    print(f"  run {r['run']:2d}: {fmt(r['params'])}   logL = {r['logL']:,.2f}")

best_run = max((r for r in runs if is_finite(r)), key=lambda r: r["logL"])   # nan = calculation failed
best = best_run["params"]
T_pulse = best["u"] * best["T_split"]
at_bound = [p for p in PARAM_NAMES
            if min(abs(np.log10(best[p]) - np.log10(b)) for b in BOUNDS[p]) < 1e-3]
n_same = sum(1 for r in runs if is_finite(r) and r["logL"] > best_run["logL"] - 0.01)
print(f"\nBest fit: {fmt(best)}   logL = {best_run['logL']:,.2f}")
print(f"  {n_same} of {N_RESTARTS} runs reached it")
print(f"  ZI size change: x{best['N_recent'] / best['N_ANC']:.3g} "
      f"({'expansion' if best['N_recent'] > best['N_ANC'] else 'contraction'}) {best['T_change']:,.0f} generations ago")
if at_bound:
    print(f"  at the edge of its search range: {', '.join(at_bound)}")

# Step 2: Save, compared with the other models
others = {}
for name in ("ghost_pulse_size_change", "ghost_size_change", "ghost_pulse", "ghost_migration", "size_change", "constant_size"):
    f = RESULTS_DIR / name / "ld_fit" / "fit.pkl"
    if f.exists():
        o = load_fit(f)
        others[name] = {"best_params": o["best_params"], "best_logL": o["best_logL"],
                        "n_params": o["n_params"], "logL_gain": best_run["logL"] - o["best_logL"]}
        print(f"vs {name}: logL {o['best_logL']:,.2f}, difference {best_run['logL'] - o['best_logL']:+,.2f} "
              f"({len(PARAM_NAMES) - o['n_params']:+d} parameters)")

save_fit({
    "model": MODEL_NAME,
    "empirical_ld": str(EMPIRICAL_LD),
    "r_bins": [float(x) for x in r_bins],
    "bounds": {n: list(b) for n, b in BOUNDS.items()},
    "optimizer": {"algorithm": OPT_ALGORITHM, "maxeval": OPT_MAXEVAL, "n_restarts": N_RESTARTS},
    "best_run": best_run,
    "best_params": best,
    "derived": {"T_pulse": T_pulse},
    "best_logL": best_run["logL"],
    "at_bound": at_bound,
    "n_params": len(PARAM_NAMES),
    "comparison": others,
    "runs": runs,
}, OUT_DIR / "fit.pkl")

# Step 3: Best fit vs. the data, alone, then with the other ghost models
label = f"ghost pulse + migration + size change, best fit (logL = {best_run['logL']:,.1f})"
title = f"ZI LD decay: best-fit ghost pulse + migration + size-change model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})"
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"],
    curves={label: ld_curve(model, best, r_bins)},
    title=title, out_png=OUT_DIR / "best_fit_ld_only.png", colors=[COLOR],
)
curves, colors = {label: ld_curve(model, best, r_bins)}, [COLOR]
for name, color in OTHER_COLORS.items():
    if name in others:
        fn, _ = MODELS[name]
        curves[f"{name.replace('_', ' ')}, best fit (logL = {others[name]['best_logL']:,.1f})"] = \
            ld_curve(fn, others[name]["best_params"], r_bins)
        colors.append(color)
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"], curves=curves,
    title=title, out_png=OUT_DIR / "best_fit_ld.png", colors=colors,
)
