#!/usr/bin/env python3
"""
Collect a parametric bootstrap (calibration_bootstrap.smk) into one table per
quantity -- one row per calibration replicate -- and summarize the predictions
against the parameters the replicates were simulated at (theta_hat, the
real-data prediction in fitted_params.json).

Writes:
  features_df.pkl      normalized features, n_reps x n_model_features
  features_raw_df.pkl  the same features before normalization
  predictions.csv      model predictions, n_reps x n_params
  bootstrap_summary.json, per parameter:
    theta_hat, mean, median, sd, bias (mean - theta_hat), rel_bias,
    sd_log10 (SE on the log10 scale the model works in),
    percentile_ci_95   [q2.5, q97.5] of the bootstrap predictions
    basic_ci_95        the percentile interval reflected about theta_hat on the
                       log10 scale: [theta_hat^2 / q97.5, theta_hat^2 / q2.5]
                       (corrects for the estimator's bias)
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _stack(paths, rep_ids):
    rows = []
    for p, r in zip(paths, rep_ids):
        df = _load_pickle(p)
        if len(df) != 1:
            raise SystemExit(f"{p}: expected one row, got {len(df)}")
        rows.append(df.set_axis([f"replicate_{r}"]))
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", required=True, type=Path)
    ap.add_argument("--train-features", required=True, type=Path)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--features-raw", nargs="+", required=True)
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--rep-ids", nargs="+", required=True, type=int)
    ap.add_argument("--restarts", type=int, default=None)
    ap.add_argument("--out-features", required=True, type=Path)
    ap.add_argument("--out-features-raw", required=True, type=Path)
    ap.add_argument("--out-predictions", required=True, type=Path)
    ap.add_argument("--out-summary", required=True, type=Path)
    a = ap.parse_args()
    if not len(a.features) == len(a.features_raw) == len(a.predictions) == len(a.rep_ids):
        raise SystemExit("--features/--features-raw/--predictions/--rep-ids lengths differ")

    train_cols = list(_load_pickle(a.train_features).columns)
    feats = _stack(a.features, a.rep_ids)
    raw = _stack(a.features_raw, a.rep_ids)

    # build_real_prediction_dataset.py runs with --allow-missing (as the real
    # data does) and zero-fills absent columns; for a bootstrap a silently
    # zero-filled fit would be wrong, so every model column must be present.
    raw_model = raw.reindex(columns=train_cols)
    bad = raw_model.isna()
    if bad.any().any():
        where = {r: list(bad.columns[bad.loc[r]])[:5] for r in bad.index[bad.any(axis=1)]}
        raise SystemExit(f"missing model features (would have been zero-filled): {where}")
    feats = feats.loc[:, train_cols]

    preds = []
    for p, r in zip(a.predictions, a.rep_ids):
        j = json.loads(Path(p).read_text())
        preds.append(pd.Series(j["predictions"], name=f"replicate_{r}"))
    preds = pd.DataFrame(preds)

    truth = json.loads(a.truth.read_text())
    summary = {"n_replicates": len(preds), "restarts_per_engine": a.restarts, "parameters": {}}
    # Targets with no simulated-at value (e.g. bgs_target_coverage_frac when
    # selection is off) stay in predictions.csv but have nothing to compare to.
    skipped = [p for p in preds.columns if p not in truth]
    if skipped:
        summary["not_summarized"] = skipped
    for p in [c for c in preds.columns if c in truth]:
        x = preds[p].to_numpy(float)
        th = float(truth[p])
        q_lo, q_hi = np.quantile(x, [0.025, 0.975])
        lx = np.log10(x)
        summary["parameters"][p] = {
            "theta_hat": th,
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "sd": float(x.std(ddof=1)),
            "bias": float(x.mean() - th),
            "rel_bias": float((x.mean() - th) / th),
            "sd_log10": float(lx.std(ddof=1)),
            "percentile_ci_95": [float(q_lo), float(q_hi)],
            "basic_ci_95": [float(th ** 2 / q_hi), float(th ** 2 / q_lo)],
        }

    for path in (a.out_features, a.out_features_raw, a.out_predictions, a.out_summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_pickle(a.out_features)
    raw_model.to_pickle(a.out_features_raw)
    preds.to_csv(a.out_predictions)
    a.out_summary.write_text(json.dumps(summary, indent=2))

    print(f"features {feats.shape}, predictions {preds.shape} -> {a.out_summary.parent}")
    print(f"{'param':10s} {'theta_hat':>11s} {'boot mean':>11s} {'rel bias':>9s} {'95% percentile CI':>28s}")
    for p, s in summary["parameters"].items():
        lo, hi = s["percentile_ci_95"]
        print(f"{p:10s} {s['theta_hat']:11.4g} {s['mean']:11.4g} {s['rel_bias']:+9.1%} [{lo:11.4g}, {hi:11.4g}]")


if __name__ == "__main__":
    main()
