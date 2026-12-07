#!/usr/bin/env python3
# snakemake_scripts/compare_calibration_ppc.py
#
# Overlay several calibration_simulate replicate sets (e.g. moments best fit
# vs. xgboost prediction) against the observed SFS:
#   row 1: side-by-side violins of pi / Tajima's D / FST per sim set + observed
#   row 2: normalized 1D SFS per pop -- observed vs. mean (+5-95% band) per set
# Reuses calibration_ppc.py's stats/projection so numbers match the per-set PPCs.
#
# Usage:
#   python snakemake_scripts/compare_calibration_ppc.py \
#     --config config_files/experiment_config_IM_both_grow_from_ancestor.json \
#     --combined-sfs <obs.sfs.pkl> --combined-sfs-meta <obs.sfs.meta.json> \
#     --set moments=<calib_dir_A> --set xgboost=<calib_dir_B> \
#     --out <out.png>

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_ppc import (  # noqa: E402
    _fill, _norm_sfs, _strip_corners, load_calibration_sfs, stats_from_sfs,
)

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--combined-sfs", required=True, type=Path)
    ap.add_argument("--combined-sfs-meta", required=True, type=Path)
    ap.add_argument("--set", action="append", required=True,
                    help="label=calibration_dir (repeatable)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    p1, p2 = list(cfg["num_samples"].keys())
    L = float(json.loads(args.combined_sfs_meta.read_text())["sequence_length"])

    with open(args.combined_sfs, "rb") as fh:
        obs = _strip_corners(pickle.load(fh))
    n1, n2 = obs.shape[0] - 1, obs.shape[1] - 1
    obs_stats = stats_from_sfs(obs, L)
    obs_1d = {p1: _fill(obs.marginalize([1])), p2: _fill(obs.marginalize([0]))}

    sets = []
    for spec in args.set:
        label, d = spec.split("=", 1)
        sfs_list = load_calibration_sfs(Path(d), [n1, n2])
        sets.append({
            "label": label,
            "stats": [stats_from_sfs(s, L) for s in sfs_list],
            p1: np.array([_norm_sfs(_fill(s.marginalize([1]))) for s in sfs_list]),
            p2: np.array([_norm_sfs(_fill(s.marginalize([0]))) for s in sfs_list]),
        })

    keys = ["pi_pop1", "pi_pop2", "tajima_d_pop1", "tajima_d_pop2", "fst"]
    labels = [f"π ({p1})", f"π ({p2})", f"Tajima's D ({p1})", f"Tajima's D ({p2})", r"$F_{ST}$"]

    fig = plt.figure(figsize=(22, 11))
    gs = fig.add_gridspec(2, 10, hspace=0.35, wspace=1.2)

    summary = {}
    for i, (k, lab) in enumerate(zip(keys, labels)):
        ax = fig.add_subplot(gs[0, 2 * i: 2 * i + 2])
        summary[lab] = {"observed": obs_stats[k]}
        for j, s in enumerate(sets):
            vals = np.array([d[k] for d in s["stats"] if np.isfinite(d[k])])
            vp = ax.violinplot(vals, positions=[j], showmedians=True, widths=0.8)
            for b in vp["bodies"]:
                b.set_facecolor(COLORS[j]); b.set_alpha(0.45)
            for part in ("cmedians", "cmins", "cmaxes", "cbars"):
                vp[part].set_color(COLORS[j])
            pct = float(np.mean(vals <= obs_stats[k]) * 100)
            summary[lab][s["label"]] = {
                "median": float(np.median(vals)),
                "p5": float(np.percentile(vals, 5)),
                "p95": float(np.percentile(vals, 95)),
                "obs_percentile": pct,
            }
            ax.text(j, 1.0, f"{pct:.0f}%", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=COLORS[j])
        ax.axhline(obs_stats[k], color="red", lw=0.8, ls=":", alpha=0.6)
        ax.plot([(len(sets) - 1) / 2], [obs_stats[k]], "o", color="red", ms=8,
                zorder=5, label="observed")
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([s["label"] for s in sets], fontsize=9)
        ax.set_title(lab, fontsize=11, pad=14)
        if i == 0:
            ax.legend(fontsize=8, loc="lower left")

    for c, pop in enumerate([p1, p2]):
        ax = fig.add_subplot(gs[1, 5 * c: 5 * c + 5])
        o = _norm_sfs(obs_1d[pop])
        bins = np.arange(len(o))[1:-1]
        for j, s in enumerate(sets):
            m = s[pop]
            ax.fill_between(bins, np.percentile(m, 5, axis=0)[1:-1],
                            np.percentile(m, 95, axis=0)[1:-1], color=COLORS[j], alpha=0.2)
            ax.plot(bins, m.mean(axis=0)[1:-1], color=COLORS[j], lw=1.6, marker="o", ms=3,
                    label=f"mean {s['label']} sims (5–95% band)")
        ax.plot(bins, o[1:-1], color="red", lw=1.8, marker="o", ms=3, label="observed")
        ax.set_xticks(bins)
        ax.set_xlabel("Derived allele count")
        ax.set_ylabel("Proportion of segregating sites")
        ax.set_title(f"1D SFS (unfolded) — {pop}", fontsize=11)
        ax.legend(fontsize=8)

    n_reps = ", ".join(f"{s['label']}: n={len(s['stats'])}" for s in sets)
    fig.suptitle((args.title or f"Calibration PPC comparison — {cfg['demographic_model']}")
                 + f"\n({n_reps}; % = observed percentile within sims)", fontsize=13)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
