"""Summary MSEs for model_error.json, shared by the linear, random-forest and
XGBoost training scripts.

All errors are computed on the NORMALIZED targets the models are trained on
(see src/feature_extraction_helpers.py):

  * demographic parameters: z-score of log10(value), using mu/sigma of the
    log-uniform prior (prior_stats);
  * BGS coverage (bgs_target_coverage_frac): linear z-score, using mu/sigma
    of its uniform prior (coverage_stats).

Under its prior every normalized target therefore has mean 0 and variance 1,
so an MSE of 1.0 means "no better than always predicting the prior mean" for
every target alike. That puts the per-parameter MSEs, the BGS MSE and the
averages below on one common scale, and makes averaging across them fair.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

BGS_COVERAGE_COL = "bgs_target_coverage_frac"


def has_bgs_target(target_names: Sequence[str], y_train) -> bool:
    """True when BGS coverage is a real target.

    Neutral (msprime) runs still carry the column, as a constant 0.0 that is
    never normalized; a model predicts it perfectly, so including it would
    pull the averages toward 0. Treat it as a target only if it varies.
    """
    names = list(target_names)
    if BGS_COVERAGE_COL not in names:
        return False
    col = np.asarray(y_train, dtype=float)[:, names.index(BGS_COVERAGE_COL)]
    return bool(np.nanstd(col) > 0)


def summary_mse(
    y_true,
    y_pred,
    target_names: Sequence[str],
    *,
    include_bgs: bool,
) -> Dict[str, float | None]:
    """Per-split summary MSEs over normalized targets.

    Returns
      demographic_mse          mean MSE over the demographic parameters only
      bgs_mse                  MSE of BGS coverage (None if no BGS target)
      demographic_bgs_mse      mean MSE over demographic parameters + BGS
                               coverage, each weighted equally (None if no
                               BGS target)
    """
    names = list(target_names)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    per = np.mean((yt - yp) ** 2, axis=0)  # one MSE per target column

    demog_idx = [i for i, n in enumerate(names) if n != BGS_COVERAGE_COL]
    out: Dict[str, float | None] = {
        "demographic_mse": float(np.mean(per[demog_idx])) if demog_idx else None,
        "bgs_mse": None,
        "demographic_bgs_mse": None,
    }
    if include_bgs:
        j = names.index(BGS_COVERAGE_COL)
        out["bgs_mse"] = float(per[j])
        out["demographic_bgs_mse"] = float(np.mean(per[demog_idx + [j]]))
    return out


def add_summary_mse(
    err: dict,
    target_names: Sequence[str],
    splits: Dict[str, tuple],
) -> dict:
    """Add '<split>_summary' blocks to a model_error.json dict.

    splits: {"training": (y_true, y_pred), "validation": (y_true, y_pred)}.
    BGS is detected from the training targets so every split agrees.
    """
    y_train = splits["training"][0]
    include_bgs = has_bgs_target(target_names, y_train)
    err["has_bgs_target"] = include_bgs
    err["mse_scale_note"] = (
        "All MSEs are on normalized targets: log10 z-score from the prior for "
        "demographic parameters, linear z-score from the prior for BGS "
        "coverage. Each target has variance 1 under its prior, so 1.0 = "
        "predicting the prior mean, for every target."
    )
    for split, (yt, yp) in splits.items():
        if yt is None or yp is None:
            continue
        err[f"{split}_summary"] = summary_mse(
            yt, yp, target_names, include_bgs=include_bgs
        )
    return err
