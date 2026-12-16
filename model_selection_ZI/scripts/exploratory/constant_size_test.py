# Constant size test on ZI
'''
This script will do Moments-LD on the constant size model with ZI data. There is a single population only that stays at a constant size. The only parameter here will be N_ANC. What I want to see first is what the LD curves look like under that model. 

These will be the steps: 
    1. Specify the constant pop size model 
    2. Generate theoretical curves for LD under that model, with different pop sizes to get a sense of what is going on. 
    3. Optimize the pop size parameter and generate the model fit to the data. Compare against the empirical LD curves. 
    4. Extract the likelihood from this model fit. 
'''

# Step 1: Specify the constant pop size model

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
from typing import Dict, Optional
import demes
import pickle
import numpy as np

def constant_size_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """One population that stays the same size forever. Only parameter: N_ANC."""
    b = demes.Builder()
    b.add_deme(
        "ZI",
        epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=0)],
    )
    return b.resolve()


## 1.1 Write a function to generate a demes graph from a parameter dictionary

lower_bound = 3162
upper_bound = 3_000_000
N_values = np.logspace(np.log10(lower_bound), np.log10(upper_bound), num=10)

graphs = {}
for N in N_values:
    graphs[N] = constant_size_model({"N_ANC": N})
    print(f"N_ANC = {N:,.0f}")

# 2. Generate theoretical curves for LD under that model, with different pop sizes to get a sense of what is going on.

# The ZI data, the r bins and the pipeline's likelihood all come from ld_data.py,
# which the other model scripts use too, so every model is scored on the same data.
# To change the r bins, edit R_BINS in ld_data.py.
import json
import nlopt
from plotting import plot_ld_fit, plot_best_fit, plot_profile   # plotting.py, same folder as this script
import ld_data
from ld_data import REPO_ROOT, EMPIRICAL_LD, OPT_ALGORITHM, OPT_MAXEVAL
from src.MomentsLD_inference import optimize_parameters

# Every output of this script goes in results/constant_size/ld_fit/
OUT_DIR = ld_data.fit_dir("constant_size", "ld_fit")

## 2.1 Load the empirical ZI LD curves (all 173 ZI flies, one population, sex-averaged map).
data = ld_data.load_ld_data()
mv, r_bins, r_mids, n_bins = data["mv"], data["r_bins"], data["r_mids"], data["n_bins"]
emp, emp_se = data["emp"], data["emp_se"]

## 2.2 Theoretical curves, one per N_ANC value.
def ld_curve(N):
    """Expected sigma_D^2 and sigma_Dz per r bin under constant size N."""
    return ld_data.ld_curve(constant_size_model, {"N_ANC": N}, r_bins)

curves = {N: ld_curve(N) for N in N_values}

## 2.3 Score each size against the data, with the same likelihood the momentsLD fits use.
# Higher log-likelihood = better fit. We use a fine grid of sizes (200 values) so the
# best one is pinned down, separately from the handful of curves drawn above.
def score(N):
    """Log-likelihood of the ZI data under constant size N: total, sigma_D^2 only, sigma_Dz only."""
    return ld_data.score(constant_size_model, {"N_ANC": N}, mv, r_bins)

N_grid = np.logspace(np.log10(lower_bound), np.log10(upper_bound), num=200)
scores = np.array([score(N) for N in N_grid])          # columns: total, DD, Dz
best = {name: N_grid[np.argmax(scores[:, j])] for j, name in enumerate(["total", "DD", "Dz"])}
print(f"Best N_ANC using both statistics : {best['total']:,.0f}  (logL = {scores[:, 0].max():,.1f})")
print(f"Best N_ANC using sigma_D^2 only  : {best['DD']:,.0f}")
print(f"Best N_ANC using sigma_Dz only   : {best['Dz']:,.0f}")

# One line per "best": the size that fits both statistics together, and the size
# that fits each statistic on its own.
best_curves = {
    f"best for both (N = {best['total']:,.0f})": ld_curve(best["total"]),
    f"best for $\\sigma_D^2$ only (N = {best['DD']:,.0f})": ld_curve(best["DD"]),
    f"best for $\\sigma_{{Dz}}$ only (N = {best['Dz']:,.0f})": ld_curve(best["Dz"]),
}

## 2.4 Plot: the data, the three best sizes, the other sizes in gray.
plot_ld_fit(
    r_mids=r_mids,
    emp=emp,
    emp_se=emp_se,
    curves=curves,
    best_curves=best_curves,
    title=f"ZI LD vs. constant-size model  (r = {r_bins[0]:g} to {r_bins[-1]:g})",
    out_png=OUT_DIR / "theoretical_ld.png",
)


# Step 3: Optimize N_ANC with the pipeline's momentsLD optimizer
# (optimize_parameters in src/MomentsLD_inference.py). It maximises the same
# log-likelihood as the scores above, searching in log10(N) between the bounds.
# Settings match the ZI configs (experiment_config_IM_ZI_FR.json, ghost_ld/configs/ZI.json).
# OPT_ALGORITHM and OPT_MAXEVAL come from ld_data.py.
N_RESTARTS = 100              # independent runs from random starting sizes
rng = np.random.default_rng(42)

runs = []
for run in range(N_RESTARTS):
    # Random starting size, spread evenly on a log scale between the bounds.
    start_N = 10 ** rng.uniform(np.log10(lower_bound), np.log10(upper_bound))
    params, ll, status = optimize_parameters(
        start_values=np.array([start_N]),
        lower_bounds=np.array([lower_bound]),
        upper_bounds=np.array([upper_bound]),
        param_names=["N_ANC"],
        demographic_model=constant_size_model,
        r_bins=r_bins,
        empirical_data=mv,
        populations=["ZI"],
        algorithm=getattr(nlopt, OPT_ALGORITHM),
        maxeval=OPT_MAXEVAL,
        verbose=False,
    )
    runs.append({"run": run, "start_N_ANC": float(start_N),
                 "N_ANC": float(params[0]), "logL": float(ll), "status": int(status)})
    print(f"run {run:2d}: start N = {start_N:12,.0f}  ->  N_ANC = {params[0]:12,.0f}   logL = {ll:,.2f}")

best_run = max(runs, key=lambda r: r["logL"])
print(f"\nOptimizer best : N_ANC = {best_run['N_ANC']:,.0f}   logL = {best_run['logL']:,.2f}")
print(f"Grid-search best: N_ANC = {best['total']:,.0f}   logL = {scores[:, 0].max():,.2f}")

# Step 4: Save the likelihood (and the rest of the fit) for model comparison.
fit = {
    "model": "constant_size",
    "empirical_ld": str(EMPIRICAL_LD),
    "r_bins": [float(x) for x in r_bins],
    "bounds": {"N_ANC": [lower_bound, upper_bound]},
    "optimizer": {"algorithm": OPT_ALGORITHM, "maxeval": OPT_MAXEVAL, "n_restarts": N_RESTARTS},
    "best_run": best_run,   # which run won: run number, start, final N_ANC, logL, optimizer status
    "best_params": {"N_ANC": best_run["N_ANC"]},
    "best_logL": best_run["logL"],
    "n_params": 1,
    "runs": runs,
}
fit_pkl = OUT_DIR / "fit.pkl"
ld_data.save_fit(fit, fit_pkl)

# Step 5: Plot the best-fit LD decay curves (optimizer's N_ANC) against the ZI data.
plot_best_fit(
    r_mids=r_mids,
    emp=emp,
    emp_se=emp_se,
    fit_curve=ld_curve(best_run["N_ANC"]),
    fit_label=f"constant size, best fit (N_ANC = {best_run['N_ANC']:,.0f}, logL = {best_run['logL']:,.1f})",
    title=f"ZI LD decay: best-fit constant-size model vs. data  (r = {r_bins[0]:g} to {r_bins[-1]:g})",
    out_png=OUT_DIR / "best_fit_ld.png",
)

# Step 6: Profile likelihood -- how well do the data pin down N_ANC?
# With one parameter there is nothing else to re-optimize, so the profile is just
# the log-likelihood at each N_ANC, here across the whole prior range.
# Sharp peak = well identified; flat top = poorly identified.
PROFILE_POINTS = 201         # sizes scored, spread evenly on a log scale from lower_bound to upper_bound

N_best = best_run["N_ANC"]
N_prof = np.logspace(np.log10(lower_bound), np.log10(upper_bound), PROFILE_POINTS)
N_prof = np.sort(np.append(N_prof, N_best))   # include the best value so the curve reaches its peak
ll_prof = np.array([score(N)[0] for N in N_prof])
delta_ll = ll_prof - best_run["logL"]

plot_profile(
    N_grid=N_prof,
    delta_ll=delta_ll,
    best_N=N_best,
    param_name="N_ANC",
    title="Profile likelihood of N_ANC (constant-size model, ZI)",
    out_png=OUT_DIR / "profile_N_ANC.png",
)

fit["profile"] = {"N_ANC": [float(x) for x in N_prof], "delta_logL": [float(x) for x in delta_ll]}
ld_data.save_fit(fit, fit_pkl)
