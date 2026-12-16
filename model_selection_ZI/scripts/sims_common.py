"""
Shared pieces for the msprime simulation study (model_selection_ZI/sims/Snakefile):
the settings in sims/config.yaml, where each dataset's files go, and how
parameters are drawn (for the simulations and for random fit starts).

A "dataset" is "real" (the ZI data) or a simulation number 0 .. n_sims-1.
Everything goes under results/<model>/sim_study/, so the model's earlier fits in
results/<model>/ld_fit/ etc. are never touched:
  real/ld_fit/, real/sfs_fit_proj<n>/       fits to the real data: runs/run_<k>.pkl, fit.pkl
  sims/params.json                          the parameters drawn for every simulation
  sims/sim_config.json                      settings handed to the pipeline's LD scripts
  sims/replicate_<i>/                       one simulation:
      true_params.json, tree_sequence.trees, sfs.pkl,
      ld/means.varcovs.pkl                  LD as computed by the pipeline (full covariance)
      ld/means.varcovs.diag.pkl             the same, variances only (as the real LD)
      ld_fit/, sfs_fit_proj<n>/             fits to this simulation, as for the real data
"""
import json
import pickle
from pathlib import Path
from typing import Dict, Union

import numpy as np
import yaml

from ld_data import REPO_ROOT, RESULTS_DIR

CONFIG_FILE = REPO_ROOT / "model_selection_ZI" / "sims" / "config.yaml"


def load_config(path: Path = CONFIG_FILE) -> Dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def repo_path(p: str) -> Path:
    """A path from config.yaml (relative to the repo root) as an absolute path."""
    return (REPO_ROOT / p).resolve()


def study_dir(cfg: Dict) -> Path:
    return RESULTS_DIR / cfg["model"] / "sim_study"


def sims_dir(cfg: Dict) -> Path:
    return study_dir(cfg) / "sims"


def replicate_dir(cfg: Dict, i: int) -> Path:
    return sims_dir(cfg) / f"replicate_{int(i)}"


def dataset_dir(cfg: Dict, dataset: Union[str, int]) -> Path:
    """Folder holding a dataset's fits: results/<model>/sim_study/real/ for the real data."""
    return study_dir(cfg) / "real" if str(dataset) == "real" else replicate_dir(cfg, int(dataset))


def fit_kind(cfg: Dict, method: str) -> str:
    """Subfolder name of a fit: ld_fit, or sfs_fit_proj<n>."""
    if method == "ld":
        return "ld_fit"
    if method == "sfs":
        return f"sfs_fit_proj{int(cfg['projection'])}"
    raise ValueError(f"method must be ld or sfs, got {method!r}")


def kept_fraction(cfg: Dict) -> float:
    """Fraction of the real SNPs kept in the SFS (sequence_length / region_length)."""
    meta = json.loads(repo_path(cfg["real_sfs_meta"]).read_text())
    return float(meta["sequence_length"]) / float(meta["region_length"])


def model_bounds(cfg: Dict, param_names, with_misid: bool) -> Dict[str, tuple]:
    """Bounds for the model's parameters (in model order), plus p_misid for the SFS."""
    names = list(param_names) + (["p_misid"] if with_misid else [])
    missing = [n for n in names if n not in cfg["bounds"]]
    if missing:
        raise ValueError(f"config.yaml bounds has no entry for {missing}")
    return {n: tuple(float(x) for x in cfg["bounds"][n]) for n in names}


def draw(bounds: Dict[str, tuple], uniform, rng: np.random.Generator) -> Dict[str, float]:
    """One parameter set: log-uniform within bounds, uniform for names in `uniform`."""
    out = {}
    for n, (lo, hi) in bounds.items():
        if n in uniform:
            out[n] = float(rng.uniform(lo, hi))
        else:
            out[n] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return out


def save_pkl(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


def load_pkl(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
