# Ghost migration test on ZI
'''
momentsLD on ZI with an unsampled "ghost" population that sends migrants into ZI.

Model (4 parameters, in models.py):
    ZI stays at size N_ANC the whole time.
    T_split generations ago, a ghost population of size N_ghost splits off from ZI.
    From then until today, a fraction m of ZI's genes each generation come from the
    ghost (one-way, ghost -> ZI).

Migrants bring chromosome chunks carrying the ghost's own variants, which travel
together in ZI: that can add long-range LD, which a single population can't make.

These will be the steps:
    1. Example curves: the same ZI and ghost with more and more migration, vs. the data.
    2. Optimize the 4 parameters with the pipeline's momentsLD optimizer, several random starts.
    3. Save the fit to results/ghost_migration/ld_fit/fit.pkl, compared with the other models.
    4. Plot the best fit against the ZI data, with the constant-size and size-change best fits.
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

MODEL_NAME = "ghost_migration"
model, PARAM_NAMES = MODELS[MODEL_NAME]           # ["N_ANC", "N_ghost", "T_split", "m"]
OUT_DIR = fit_dir(MODEL_NAME, "ld_fit")

BOUNDS = {
    "N_ANC":   (100, 3_000_000),
    "N_ghost": (100, 3_000_000),
    "T_split": (100, 10_000_000),     # generations ago
    "m":       (1e-8, 1e-4),           # fraction of ZI's genes from the ghost, per generation
}

# Step 1: Example curves: more and more migration from the same ghost
data = load_ld_data()
r_bins, r_mids, mv = data["r_bins"], data["r_mids"], data["mv"]
base = {"N_ANC": 1e6, "N_ghost": 1e5, "T_split": 1e5}
examples = {f"m = {m:g}": {**base, "m": m} for m in (1e-8, 1e-6, 1e-5, 1e-4)}
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"],
    curves={label: ld_curve(model, p, r_bins) for label, p in examples.items()},
    title="Example curves: ZI 1,000,000, ghost 100,000 split 100,000 generations ago, more and more migration",
    out_png=OUT_DIR / "examples.png",
    colors=["#8a8a8a", "#84b9f3", "#2370cd", "#0e3d7e"],
)

# Step 2: Optimize (pipeline's optimize_parameters, through fit_once in ld_data.py)
N_RESTARTS = 50
N_WORKERS = 10
rng = np.random.default_rng(42)
starts = [random_start(BOUNDS, rng) for _ in range(N_RESTARTS)]


def one_run(i: int) -> Dict:
    params, ll, status = fit_once(model, PARAM_NAMES, starts[i], BOUNDS, mv, r_bins)
    return {"run": i, "start": starts[i], "params": params, "logL": ll, "status": status}


def fmt(p: Dict) -> str:
    return (f"N_ANC = {p['N_ANC']:11,.0f}  N_ghost = {p['N_ghost']:11,.0f}  "
            f"T_split = {p['T_split']:11,.0f}  m = {p['m']:.2e}")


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
print(f"  scaled migration 2 * N_ANC * m = {2 * best['N_ANC'] * best['m']:.3g} migrant copies per generation")
if at_bound:
    print(f"  at the edge of its search range: {', '.join(at_bound)}")

# Step 3: Save, compared with the other models
others = {}
for name in ("constant_size", "size_change"):
    f = RESULTS_DIR / name / "ld_fit" / "fit.pkl"
    if f.exists():
        o = load_fit(f)
        others[name] = {"best_params": o["best_params"], "best_logL": o["best_logL"],
                        "n_params": o["n_params"], "logL_gain": best_run["logL"] - o["best_logL"]}
        print(f"vs {name}: logL {o['best_logL']:,.2f}, ghost migration better by "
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

# Step 4: Best fit vs. the data, alone, then with the other models' best fits
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"],
    curves={f"ghost migration, best fit (logL = {best_run['logL']:,.1f})": ld_curve(model, best, r_bins)},
    title=f"ZI LD decay: best-fit ghost-migration model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})",
    out_png=OUT_DIR / "best_fit_ld_only.png", colors=[BLUE],
)
curves = {f"ghost migration, best fit (logL = {best_run['logL']:,.1f})": ld_curve(model, best, r_bins)}
colors = [BLUE]
for name, color in (("size_change", ORANGE), ("constant_size", "#8a8a8a")):
    if name in others:
        fn, _ = MODELS[name]
        curves[f"{name.replace('_', ' ')}, best fit (logL = {others[name]['best_logL']:,.1f})"] = \
            ld_curve(fn, others[name]["best_params"], r_bins)
        colors.append(color)
plot_curves_vs_data(
    r_mids=r_mids, emp=data["emp"], emp_se=data["emp_se"], curves=curves,
    title=f"ZI LD decay: best-fit ghost-migration model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})",
    out_png=OUT_DIR / "best_fit_ld.png", colors=colors,
)
