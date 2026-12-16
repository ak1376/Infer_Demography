"""
Shared pieces for the ZI model-selection scripts: the ZI LD data, the r bins,
and the pipeline's momentsLD likelihood.

Every model script imports from here, so every model is scored on exactly the
same data and the same r bins. Their log-likelihoods can only be compared if
that is true.
"""
import logging
import pickle
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import nlopt

REPO_ROOT = Path(__file__).resolve().parents[2]   # .../Infer_Demography
sys.path.insert(0, str(REPO_ROOT))
logging.getLogger().setLevel(logging.WARNING)      # hide the pipeline's [DEBUG] messages

from src.MomentsLD_inference import (  # noqa: E402
    compute_theoretical_ld,
    prepare_data_for_comparison,
    compute_composite_likelihood,
    optimize_parameters,
)

# Inputs kept with this folder (in git), so it runs anywhere the repo is checked
# out (e.g. Talapas) without ghost_ld/ or factorial_ld/. See data/README.md.
INPUT_DIR = REPO_ROOT / "model_selection_ZI" / "data"

# The empirical ZI LD curves: all 173 ZI flies, one population, sex-averaged map.
# Made in ghost_ld/ from Andy's masked v2 VCF (Chr2R); a copy of
# ghost_ld/results/ZI/sexavg/ld/means.varcovs.pkl.
EMPIRICAL_LD = INPUT_DIR / "Chr2R.ZI.sexavg.ld.means.varcovs.pkl"
POPULATIONS = ["ZI"]

# The r bins (recombination distance between two SNPs) to use, as bin edges.
# These must be edges of bins in the data file: the LD was already summarised in
# those bins, so new bins can't be made here. You can only pick which ones to keep,
# as one unbroken run (e.g. start at 1e-06 to drop the 0 to 1e-06 bin).
# The data file's edges are:
#   0, 1e-06, 1.58489e-06, 2.51189e-06, 3.98107e-06, 6.30957e-06, 1e-05, 1.58489e-05,
#   2.51189e-05, 3.98107e-05, 6.30957e-05, 0.0001, 0.000158489, 0.000251189,
#   0.000398107, 0.000630957, 0.001
R_BINS = np.array([
    1e-06, 1.58489e-06, 2.51189e-06, 3.98107e-06, 6.30957e-06,
    1e-05, 1.58489e-05, 2.51189e-05, 3.98107e-05, 6.30957e-05,
    0.0001, 0.000158489, 0.000251189, 0.000398107, 0.000630957, 0.001,
])

# Optimizer settings, matching the ZI configs
# (experiment_config_IM_ZI_FR.json, ghost_ld/configs/ZI.json).
OPT_ALGORITHM = "LD_LBFGS"   # config key optimizer_algorithm
OPT_MAXEVAL = 300            # config key optimizer_maxeval

RESULTS_DIR = REPO_ROOT / "model_selection_ZI" / "results"
# Layout of results/:
#   data/                         (no longer used: inputs are in model_selection_ZI/data/)
#   <model>/ld_fit/               momentsLD fit to the LD: fit.pkl + plots
#   <model>/sfs_fit/              moments fit to the SFS:  fit.pkl + plots
#   <model>/cross_check/          each fit tested on the other data
#   comparisons/                  plots with several models side by side
DATA_DIR = RESULTS_DIR / "data"
COMPARISONS_DIR = RESULTS_DIR / "comparisons"


def fit_dir(model: str, kind: str) -> Path:
    """results/<model>/<kind>/, created if missing. kind: "ld_fit", "sfs_fit" or "cross_check"."""
    path = RESULTS_DIR / model / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_fit(fit: Dict, path: Path) -> None:
    """Write a fit (a dict) to a .pkl file."""
    with open(path, "wb") as fh:
        pickle.dump(fit, fh)
    print("Saved", path)


def load_fit(path: Path) -> Dict:
    """Read a fit written by save_fit."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_ld_data(r_bins: np.ndarray = R_BINS, path: Path = EMPIRICAL_LD) -> Dict:
    """
    Load the ZI LD data and keep only the chosen r bins.

    Returns a dict with:
      mv       the data in the form the pipeline's functions expect (means, varcovs)
      r_bins   the bin edges used
      r_mids   middle of each bin, for plotting
      n_bins   number of bins
      emp      {"DD": array, "Dz": array}  sigma_D^2 and sigma_Dz per bin
      emp_se   same shape, standard errors from the bootstrap
    """
    with open(path, "rb") as fh:
        mv = pickle.load(fh)

    # Find each chosen bin in the data file, and keep only those.
    # mv["means"] / mv["varcovs"] hold one entry per r bin, then one heterozygosity
    # entry at the end, which is always kept.
    file_bins = [(float(lo), float(hi)) for (lo, hi) in mv["bins"]]
    keep = []
    for lo, hi in zip(r_bins[:-1], r_bins[1:]):
        matches = [i for i, (flo, fhi) in enumerate(file_bins)
                   if np.isclose(flo, lo, rtol=1e-6, atol=0) and np.isclose(fhi, hi, rtol=1e-6, atol=0)]
        if not matches:
            raise ValueError(f"r bin ({lo:g}, {hi:g}) is not a bin in {path}")
        keep.append(matches[0])
    mv = {
        **mv,
        "bins": [mv["bins"][i] for i in keep],
        "means": [mv["means"][i] for i in keep] + [mv["means"][-1]],
        "varcovs": [mv["varcovs"][i] for i in keep] + [mv["varcovs"][-1]],
    }
    n_bins = len(r_bins) - 1
    print(f"Using {n_bins} r bins, from {r_bins[0]:g} to {r_bins[-1]:g}")

    # mv["means"][i] = [DD, Dz, pi2] for r bin i (already divided by pi2, so pi2 = 1).
    emp = {
        "DD": np.array([mv["means"][i][0] for i in range(n_bins)]),
        "Dz": np.array([mv["means"][i][1] for i in range(n_bins)]),
    }
    # Standard errors from the bootstrap variances (square root of the diagonal).
    emp_se = {
        "DD": np.array([np.sqrt(mv["varcovs"][i][0, 0]) for i in range(n_bins)]),
        "Dz": np.array([np.sqrt(mv["varcovs"][i][1, 1]) for i in range(n_bins)]),
    }
    return {
        "mv": mv,
        "r_bins": r_bins,
        "r_mids": (r_bins[:-1] + r_bins[1:]) / 2,
        "n_bins": n_bins,
        "emp": emp,
        "emp_se": emp_se,
    }


def ld_curve(model: Callable, params: Dict[str, float], r_bins: np.ndarray = R_BINS) -> Dict[str, np.ndarray]:
    """Expected sigma_D^2 and sigma_Dz per r bin under `model` with these parameter values."""
    names = list(params)
    ld = compute_theoretical_ld(np.log10([params[n] for n in names]), names, model, r_bins, POPULATIONS)
    n_bins = len(r_bins) - 1
    return {
        "DD": np.array([ld[i][0] for i in range(n_bins)]),
        "Dz": np.array([ld[i][1] for i in range(n_bins)]),
    }


def score(model: Callable, params: Dict[str, float], mv: Dict, r_bins: np.ndarray = R_BINS):
    """
    Log-likelihood of the data under `model` with these parameter values,
    using the pipeline's functions (the same score the momentsLD fits maximise).
    Returns (total, sigma_D^2 only, sigma_Dz only).
    """
    names = list(params)
    ld = compute_theoretical_ld(np.log10([params[n] for n in names]), names, model, r_bins, POPULATIONS)
    theory, obs, cov = prepare_data_for_comparison(ld, mv)
    total = compute_composite_likelihood(obs, cov, theory)
    # Same sum, split by statistic (entry 0 = sigma_D^2, entry 1 = sigma_Dz per r bin).
    per_stat = [
        -0.5 * sum((o[k] - t[k]) ** 2 / c[k, k] for o, c, t in zip(obs, cov, theory))
        for k in (0, 1)
    ]
    return total, per_stat[0], per_stat[1]


def fit_once(
    model: Callable,
    param_names: List[str],
    start: Dict[str, float],
    bounds: Dict[str, tuple],
    mv: Dict,
    r_bins: np.ndarray = R_BINS,
    fixed: Optional[Dict[str, float]] = None,
):
    """
    One optimizer run with the pipeline's optimize_parameters, from `start`.
    `fixed` holds parameters to keep at a set value (used for profiles).
    Returns (best params as a dict, logL, nlopt status).
    """
    fixed = fixed or {}
    params, ll, status = optimize_parameters(
        start_values=np.array([fixed.get(n, start[n]) for n in param_names]),
        lower_bounds=np.array([bounds[n][0] for n in param_names]),
        upper_bounds=np.array([bounds[n][1] for n in param_names]),
        param_names=param_names,
        demographic_model=model,
        r_bins=r_bins,
        empirical_data=mv,
        populations=POPULATIONS,
        algorithm=getattr(nlopt, OPT_ALGORITHM),
        maxeval=OPT_MAXEVAL,
        verbose=False,
        fixed_values=[fixed.get(n) for n in param_names] if fixed else None,
    )
    return {n: float(v) for n, v in zip(param_names, params)}, float(ll), int(status)


def random_start(bounds: Dict[str, tuple], rng: np.random.Generator) -> Dict[str, float]:
    """A random starting point, each parameter spread evenly on a log scale within its bounds."""
    return {n: float(10 ** rng.uniform(np.log10(lo), np.log10(hi))) for n, (lo, hi) in bounds.items()}
