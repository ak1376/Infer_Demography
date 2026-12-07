#!/usr/bin/env python3
# snakemake_scripts/build_real_prediction_dataset.py
#
# Build a single-row feature frame from the REAL-data dadi / moments / MomentsLD
# fits (+ FIM / SFS-residual payloads), formatted *identically* to the training
# features_df so it can be pushed through a trained model.
#
# The column convention mirrors src/feature_extraction_helpers.build_feature_target_tables:
#   dadi_{param}_rep_{i}, moments_{param}_rep_{i}, momentsLD_{param}_rep_{i},
#   FIM_element_{k}, SFSres_{engine}_{k}
# All three tools' best_fit.pkl share the same aggregate_opts_* schema
# (best_params/best_ll/opt_index, top-K by log-likelihood), so they're all
# consumed uniformly via fx.param_dicts() below. FIM/residual payloads are
# assembled the same way combine_results_real does (src/combine_payloads.py),
# then reindexed against train_cols below so variants that don't use them
# (wo_FIM/wo_SFSresids) simply drop the columns.
# Values are z-score normalized by the uniform-prior stats (same as training).

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path,
                    help="Experiment config JSON (for priors).")
    ap.add_argument("--real-inf-dir", required=True, type=Path,
                    help="REAL inferences root containing moments/, dadi/, MomentsLD/ best_fit.pkl")
    ap.add_argument("--ld-engine-subdir", default="MomentsLD",
                    help="Subdir name under --real-inf-dir for the MomentsLD engine "
                         "(matches Snakefile's REAL_LD_ENGINE, e.g. "
                         "'MomentsLD_Chr2L_Chr3L_genmap'). Default 'MomentsLD' for backward compat.")
    ap.add_argument("--ld-fit-pkl", type=Path, default=None,
                    help="The MomentsLD best_fit.pkl itself, wherever it is (e.g. the per-arm "
                         "fit in pooling_mode 'individual'); overrides --ld-engine-subdir.")
    ap.add_argument("--train-features", required=True, type=Path,
                    help="Training features_df.pkl used as the exact column template.")
    ap.add_argument("--empirical-norm-stats", type=Path, default=None,
                    help="datasets/empirical_norm_stats.json from the training build -- "
                         "per-column mean/std for SFSres_*/FIM_element_* columns (never "
                         "covered by the prior-based z-score). If omitted, those columns "
                         "are left at their raw scale (old behavior).")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--fim-paths", nargs="*", default=[],
                    help="Real fim/{engine}.fim.npy paths (same set combine_results_real attaches).")
    ap.add_argument("--resid-vec-paths", nargs="*", default=[],
                    help="Real sfs_residuals/{engine}/residuals_flat.npy (or _gs_coeffs.npy) paths.")
    ap.add_argument("--allow-missing", action="store_true",
                    help="Fill missing/NaN feature columns with 0 (normalized-space) "
                         "instead of erroring. Off by default.")
    return ap.parse_args()


def _load_pickle(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def main() -> None:
    args = _parse_args()

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT))
    import feature_extraction_helpers as fx  # noqa: E402
    from combine_payloads import build_fim_payload, build_residual_payload  # noqa: E402

    cfg = json.loads(args.config.read_text())
    priors = cfg["priors"]
    mu, sigma = fx.prior_stats(priors)

    emp_mu = emp_sigma = None
    if args.empirical_norm_stats is not None and args.empirical_norm_stats.exists():
        emp_stats = json.loads(args.empirical_norm_stats.read_text())
        emp_mu, emp_sigma = emp_stats["mu"], emp_stats["sigma"]

    real = args.real_inf_dir
    # ---- assemble a data blob shaped like all_inferences.pkl -------------
    data: dict = {}

    mom_path = real / "moments" / "best_fit.pkl"
    dadi_path = real / "dadi" / "best_fit.pkl"
    ld_path = args.ld_fit_pkl or (real / args.ld_engine_subdir / "best_fit.pkl")

    if mom_path.exists():
        data["moments"] = _load_pickle(mom_path)
    if dadi_path.exists():
        data["dadi"] = _load_pickle(dadi_path)
    if ld_path.exists():
        data["momentsLD"] = _load_pickle(ld_path)

    fim_payload = build_fim_payload(args.fim_paths)
    if fim_payload:
        data["FIM"] = fim_payload
    resid_payload = build_residual_payload(args.resid_vec_paths)
    if resid_payload:
        data["SFS_residuals"] = resid_payload

    # ---- build the single feature row (same logic as training, see
    # feature_extraction_helpers.build_feature_target_tables) --------------
    row: dict[str, float] = {}
    for tool in fx.TOOLS_DEFAULT:  # ("dadi", "moments", "momentsLD")
        blob = data.get(tool)
        if blob is None:
            continue
        for rep_idx, pdict in enumerate(fx.param_dicts(blob)):
            if not isinstance(pdict, dict):
                continue
            for k, v in pdict.items():
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                row[f"{tool}_{k}_rep_{rep_idx}"] = float(v)

    if isinstance(data.get("FIM"), dict) and data["FIM"]:
        engines = list(data["FIM"].keys())
        eng_pick = "moments" if "moments" in engines else engines[0]
        tri = data["FIM"].get(eng_pick, {}).get("tri_flat", None)
        if tri is not None:
            for k, v in enumerate(tri):
                row[f"FIM_element_{k}"] = float(v)

    if isinstance(data.get("SFS_residuals"), dict):
        for eng, payload in data["SFS_residuals"].items():
            if not isinstance(payload, dict):
                continue
            flat = payload.get("vector", payload.get("flat"))
            if flat is None:
                continue
            for k, v in enumerate(flat):
                row[f"SFSres_{eng}_{k}"] = float(v)

    raw_df = pd.DataFrame([row], index=["real"]).sort_index(axis=1)

    # ---- align to the exact training feature columns ---------------------
    train_cols = list(_load_pickle(args.train_features).columns)
    aligned = raw_df.reindex(columns=train_cols)

    extra = [c for c in raw_df.columns if c not in train_cols]
    missing = [c for c in train_cols if pd.isna(aligned.at["real", c])]

    if extra:
        print(f"[warn] {len(extra)} real feature columns not in the model "
              f"template were dropped (first few): {extra[:8]}")

    if missing and not args.allow_missing:
        # Group missing columns for a readable error.
        by_tool: dict[str, list[str]] = {}
        for c in missing:
            by_tool.setdefault(c.split("_", 1)[0], []).append(c)
        summary = "\n".join(f"    {t}: {len(cs)} cols e.g. {cs[:4]}"
                            for t, cs in sorted(by_tool.items()))
        raise SystemExit(
            f"[build_real_prediction_dataset] {len(missing)} of {len(train_cols)} "
            f"model feature columns are missing/NaN for the real sample:\n{summary}\n"
            f"Most commonly this means the real moments/dadi fits have fewer "
            f"replicates than the model expects. Re-run the real moments/dadi "
            f"inference with enough optimizations (real_top_k) to produce every "
            f"rep_* slot, or pass --allow-missing to zero-fill (not recommended)."
        )

    # ---- normalize (z-score by prior stats, plus empirical stats for
    # SFSres_*/FIM_element_* columns if provided), same as training --------
    norm = fx.normalise_df(aligned, mu, sigma, emp_mu=emp_mu, emp_sigma=emp_sigma)

    if missing and args.allow_missing:
        # 0 means prior mean for z-scored param columns (see normalise_df), and
        # "no deviation" for SFSres_*/FIM_element_* columns, which are never
        # z-scored -- e.g. a haploid real sample lacking the higher-frequency
        # SFS bins a diploid-trained model expects just assumes zero residual there.
        norm = norm.fillna(0.0)
        print(f"[warn] zero-filled {len(missing)} missing columns "
              f"(--allow-missing): {missing[:8]}")

    # ---- write outputs ---------------------------------------------------
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "real_features_df.pkl", "wb") as fh:
        pickle.dump(norm, fh)
    with open(out / "real_features_raw_df.pkl", "wb") as fh:
        pickle.dump(aligned, fh)

    meta = {
        "n_features": int(len(train_cols)),
        "tools_present": sorted(k for k in data.keys()),
        "n_missing_columns": int(len(missing)),
        "missing_columns": missing,
        "n_extra_columns_dropped": int(len(extra)),
        "extra_columns_dropped": extra,
        "train_features_template": str(args.train_features),
        "real_inf_dir": str(real),
        "momentsld_fit": str(ld_path),
        "normalized": True,
        "normalization": (
            "z-score by uniform-prior mean/std for parameter columns; "
            "empirical train-split mean/std for SFSres_*/FIM_element_* columns"
            if emp_mu is not None
            else "z-score by uniform-prior mean/std (matches training); "
            "SFSres_*/FIM_element_* columns left at raw scale"
        ),
    }
    (out / "real_dataset_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"✓ wrote real prediction dataset ({norm.shape[1]} features) → {out}")
    print(f"  tools present: {meta['tools_present']}")


if __name__ == "__main__":
    main()
