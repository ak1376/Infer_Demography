"""
Shared pieces for the SFS side of the ZI model-selection scripts: the ZI SFS,
the SFS a model predicts (moments), and the pipeline's SFS likelihood.

Like ld_data.py for the LD: every script that uses the SFS imports from here,
so every model is scored on exactly the same SFS.
"""
import json
import pickle
import subprocess
import sys
from typing import Dict

import moments
import nlopt
import numdifftools as nd
import numpy as np
from scipy.special import gammaln

from ld_data import REPO_ROOT, INPUT_DIR         # also puts the repo root on sys.path
from models import MODELS
from src.moments_inference import _diffusion_sfs

# Pulses (ghost -> ZI) in moments at 150 chromosomes: moments' pulse step solves a
# non-negative least-squares problem with scipy's nnls, and since scipy 1.12 nnls
# stops after 3 x (problem size) iterations and raises "Maximum number of iterations
# reached" here (moments 1.5.4, scipy 1.16), for every pulse model. Give it 50x more
# iterations. Same answer, it only tries longer: checked against moments' exact pulse
# at 20 chromosomes (where it works without this) to 1e-12.
import types
import scipy
import scipy.optimize
import moments.Manips
if tuple(int(x) for x in scipy.__version__.split(".")[:2]) >= (1, 12):
    moments.Manips._nnls = types.SimpleNamespace(
        nnls=lambda A, b: scipy.optimize.nnls(A, b, maxiter=50 * A.shape[1]))

# Mutation rate per bp per generation, from the ZI config (ghost_ld/configs/ZI.json).
MUTATION_RATE = 5.49e-9

# The ZI SFS: Chr2R, all 173 ZI flies, from the same VCFs as the LD data
# (ghost_ld/, Andy's masked v2). No site has all 173 flies called (masking +
# missing calls), so it is projected: with 150 chromosomes, 94.5% of the SNPs are kept.
PROJECTION = 150
VCF_DIR = REPO_ROOT / "ghost_ld" / "data" / "imported" / "ZI_FR" / "vcf"
POPFILE = REPO_ROOT / "ghost_ld" / "data" / "popfiles" / "ZI.popfile.txt"
# Kept in model_selection_ZI/data/ (copied from results/data/, where it was first made).
SFS_PKL = INPUT_DIR / f"Chr2R.ZI.proj{PROJECTION}.sfs.pkl"
SFS_META = SFS_PKL.with_suffix(".meta.json")


def load_sfs(n: int = PROJECTION) -> Dict:
    """
    Load the ZI SFS, making it first if it doesn't exist (slow: reads ~1 million sites).

    n below PROJECTION (150): the SFS is projected further down to n chromosomes, which
    makes moments much faster for complex models (e.g. pulses). It is the same SNPs,
    each seen in a smaller sample, so L (the effective length) stays the same.

    Returns a dict with:
      sfs   the moments.Spectrum (what the pipeline's fit_model takes)
      obs   SNP counts per derived-allele count, index 0..n
      n     number of chromosomes (the projection)
      L     effective sequence length in bp (Chr2R region, scaled down for dropped sites)
      cfg   {"mutation_rate", "sequence_length"} for the pipeline's moments functions
    """
    if not SFS_PKL.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
        # ghost_ld's one-population wrapper around the pipeline's compute_unfolded_sfs.py
        subprocess.run([
            sys.executable, str(REPO_ROOT / "ghost_ld" / "scripts" / "sfs_1pop.py"),
            "--input-vcf", str(VCF_DIR / "Chr2R.polarized.vcf.gz"),
            "--unpolarized-vcf", str(VCF_DIR / "Chr2R.trim.vcf.gz"),
            "--popfile", str(POPFILE),
            "--project", f"ZI={PROJECTION}",
            "--output-sfs", str(SFS_PKL),
            "--output-meta", str(SFS_META),
            "--output-png", str(SFS_PKL.with_suffix(".png")),
        ], check=True)

    with open(SFS_PKL, "rb") as fh:
        sfs = pickle.load(fh)
    with open(SFS_META) as fh:
        meta = json.load(fh)
    if n != PROJECTION:
        if n > PROJECTION:
            raise ValueError(f"can only project down from {PROJECTION} chromosomes, not up to {n}")
        sfs = sfs.project([n])
    obs = np.asarray(sfs.data, dtype=float)
    L = float(meta["sequence_length"])
    print(f"ZI SFS: {int(obs[1:-1].sum()):,} SNPs, {len(obs) - 1} chromosomes, L = {L / 1e6:.2f} Mb effective")
    return {"sfs": sfs, "obs": obs, "n": len(obs) - 1, "L": L,
            "cfg": {"mutation_rate": MUTATION_RATE, "sequence_length": L}}


def expected_sfs(model_name: str, params: Dict[str, float], data: Dict) -> np.ndarray:
    """
    SFS (SNP counts) that the model predicts with these parameters, with the
    pipeline's _diffusion_sfs: theta = 4 * N_ANC * mutation rate * L.

    If params has "p_misid" (fraction of SNPs whose ancestral allele was guessed
    wrong), that fraction of the SFS is flipped left-to-right with moments'
    flip_ancestral_misid. Without it, no misidentification is assumed.
    """
    model, param_names = MODELS[model_name]
    log10_vec = np.log10([params[p] for p in param_names])
    fs = _diffusion_sfs(log10_vec, model, param_names, ["ZI"], [data["n"]], data["cfg"])
    if "p_misid" in params:
        fs = moments.Misc.flip_ancestral_misid(fs, float(params["p_misid"]))
    return np.asarray(fs.data, dtype=float)


def fit_sfs(
    model_name: str,
    start: Dict[str, float],
    bounds: Dict[str, tuple],
    data: Dict,
    algorithm: str = "LD_LBFGS",
    maxeval: int = 300,
    rtol: float = 1e-8,
    maxtime: float = None,
):
    """
    One optimizer run on the ZI SFS, from `start`, over the parameters in `bounds`
    (the model's parameters, plus "p_misid" if present).

    Same recipe as the pipeline's fit_model (src/moments_inference.py), which can't
    take p_misid: search in log10 space with nlopt, numerical gradient
    (numdifftools, step 1e-4), ftol_rel = rtol, at most maxeval evaluations, and
    the best point so far if nlopt stops with an error.
    Returns (best params as a dict, full Poisson logL).
    """
    names = list(bounds)
    lb = np.log10([bounds[p][0] for p in names])
    ub = np.log10([bounds[p][1] for p in names])
    obs = data["obs"]

    def loglik(x: np.ndarray) -> float:
        return poisson_ll(obs, expected_sfs(model_name, dict(zip(names, 10 ** x)), data))

    grad_fn = nd.Gradient(loglik, n=1, step=1e-4)
    best_seen = {"x": None, "ll": -np.inf}

    def objective(x: np.ndarray, grad: np.ndarray) -> float:
        ll = loglik(x)
        if ll > best_seen["ll"]:
            best_seen.update(x=np.array(x, copy=True), ll=ll)
        if grad.size > 0:
            grad[:] = grad_fn(x)
        return ll

    opt = nlopt.opt(getattr(nlopt, algorithm), len(names))
    opt.set_lower_bounds(lb)
    opt.set_upper_bounds(ub)
    opt.set_max_objective(objective)
    opt.set_ftol_rel(rtol)
    opt.set_maxeval(maxeval)
    if maxtime:                                   # seconds; nlopt then returns its best point so far
        opt.set_maxtime(float(maxtime))
    x0 = np.clip(np.log10([start[p] for p in names]), lb, ub)
    try:
        xhat = opt.optimize(x0)
    except (nlopt.RoundoffLimited, RuntimeError, nlopt.runtime_error):
        xhat = best_seen["x"] if best_seen["x"] is not None else x0
    ll = loglik(xhat)
    if best_seen["ll"] > ll:                      # nlopt can return a slightly worse point
        xhat, ll = best_seen["x"], best_seen["ll"]
    return {p: float(v) for p, v in zip(names, 10 ** xhat)}, float(ll)


def ll_constant(obs: np.ndarray) -> float:
    """
    sum(log(data!)) over the polymorphic entries: the part of the Poisson
    log-likelihood that depends only on the data. The pipeline's optimizer leaves
    it out (it doesn't change which parameters are best); we subtract it when
    reporting, so log-likelihoods look normal (negative). Projected counts are not
    whole numbers, so log(x!) is computed as gammaln(x + 1).
    """
    return float(np.sum(gammaln(obs[1:-1] + 1)))


def poisson_ll(obs: np.ndarray, exp: np.ndarray) -> float:
    """
    Full Poisson SFS log-likelihood over the polymorphic entries (1 .. n-1 derived copies):
        sum(data * log(model) - model - log(data!))
    = the pipeline's value minus ll_constant(obs). Higher (closer to 0) is better.
    """
    o, e = obs[1:-1], exp[1:-1]
    return float(np.sum(o * np.log(e + 1e-300) - e)) - ll_constant(obs)


def summarize(exp: np.ndarray, data: Dict) -> Dict:
    """Numbers to compare an expected SFS with the data."""
    obs = data["obs"]
    return {
        "expected_snps": float(exp[1:-1].sum()),
        "observed_snps": float(obs[1:-1].sum()),
        "snp_ratio_model_over_data": float(exp[1:-1].sum() / obs[1:-1].sum()),
        "singleton_fraction_model": float(exp[1] / exp[1:-1].sum()),
        "singleton_fraction_data": float(obs[1] / obs[1:-1].sum()),
        "sfs_logL": poisson_ll(obs, exp),
    }
