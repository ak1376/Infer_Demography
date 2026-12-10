#!/usr/bin/env python3
# snakemake_scripts/compare_ld_fits.py
#
# Overlay the expected LD-decay curves of several fitted parameter sets
# (e.g. momentsLD best fit, xgboost prediction, moments SFS best fit) on the
# observed real-data LD (means.varcovs.pkl, with its 95% CI), one panel per
# LD statistic. Expected curves are computed analytically with the same
# compute_theoretical_ld() the MomentsLD optimizer and calibration_ld_ppc use,
# so no simulation is needed.
#
# --fit label=path accepts:
#   * flat {param: value} JSON (e.g. calibration_*/fitted_params.json)
#   * predict_real_data.py output ({"predictions": {...}})
#   * aggregated fit JSON/pickle with "best_params" (list, top-ranked first,
#     or a dict) -- e.g. inferences/MomentsLD_*/best_fit.pkl, inferences/moments/sfs_fit.json
#
# Usage:
#   python snakemake_scripts/compare_ld_fits.py \
#     --config config_files/experiment_config_IM_both_grow_from_ancestor.json \
#     --real-ld-pkl real_data_analysis/data/drosophila/CO_FR/processed_trimmed/ld/Chr2R_100kb/means.varcovs.pkl \
#     --fit "momentsLD=<.../MomentsLD_Chr2R_100kb/best_fit.pkl>" \
#     --fit "xgboost=<.../prediction_wo_FIM_wo_SFSresids/predictions_xgboost.json>" \
#     --out <out.pdf>

from __future__ import annotations

import argparse
import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.MomentsLD_inference import compute_theoretical_ld, _load_demographic_function  # noqa: E402

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
STATS = ["DD_0_0", "DD_0_1", "DD_1_1",
         "Dz_0_0_0", "Dz_0_1_1", "Dz_1_1_1",
         "pi2_0_0_1_1", "pi2_0_1_0_1", "pi2_1_1_1_1"]


def load_params(path: Path, names) -> dict:
    if path.suffix == ".pkl":
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
    else:
        raw = json.loads(path.read_text())
    if isinstance(raw, dict) and isinstance(raw.get("predictions"), dict):
        raw = raw["predictions"]
    if isinstance(raw, dict) and "best_params" in raw:
        bp = raw["best_params"]
        if isinstance(bp, str):
            bp = ast.literal_eval(bp)
        raw = bp[0] if isinstance(bp, list) else bp
    missing = [n for n in names if n not in raw]
    if missing:
        raise SystemExit(f"{path}: missing params {missing}")
    return {n: float(raw[n]) for n in names}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--real-ld-pkl", required=True, type=Path)
    ap.add_argument("--fit", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--mark-r", type=float, default=None,
                    help="Draw a vertical dotted line at this r (e.g. a fit's r cutoff).")
    ap.add_argument("--mark-r-label", default=None)
    ap.add_argument("--real-ld-label", default="observed (real data)",
                    help="Legend label for --real-ld-pkl.")
    ap.add_argument("--extra-obs", default=None,
                    help="label=path of a second observed means.varcovs.pkl (e.g. masked data), "
                         "drawn in black with its own 95%% CI; must use the same r bins.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default=None)
    ap.add_argument("--save-ylims", type=Path, default=None,
                    help="Write each panel's y-range to this JSON (to build shared axes across plots).")
    ap.add_argument("--ylims", type=Path, default=None,
                    help="JSON {stat: [lo, hi]} of y-ranges to apply (shared axes across plots).")
    args = ap.parse_args()
    ylims_in = json.loads(args.ylims.read_text()) if args.ylims else {}
    ylims_out = {}

    cfg = json.loads(args.config.read_text())
    pops = list(cfg["num_samples"].keys())
    p0, p1 = pops
    names = list(cfg["priors"].keys())
    demo = _load_demographic_function(cfg)

    with open(args.real_ld_pkl, "rb") as fh:
        real = pickle.load(fh)
    stat_names = list(real["stats"][0])
    edges = np.array([real["bins"][0][0]] + [b[1] for b in real["bins"]], dtype=float)
    n_bins = len(real["bins"])
    # x position per bin: geometric midpoint (first bin starts at 0 -> use half its upper edge)
    x = np.array([np.sqrt(lo * hi) if lo > 0 else hi / 2 for lo, hi in real["bins"]])

    fits = []
    for spec in args.fit:
        label, path = spec.split("=", 1)
        params = load_params(Path(path), names)
        th = compute_theoretical_ld([np.log10(params[n]) for n in names], names, demo, edges, pops)
        fits.append((label, params, th))

    import moments.LD as mL
    th_names = mL.Util.moment_names(2)[0]

    titles = {
        "DD_0_0": f"LD within {p0}  ($\\sigma_D^2$)",
        "DD_0_1": f"LD shared by {p0} & {p1}  ($D_{{{p0}}}D_{{{p1}}}$)",
        "DD_1_1": f"LD within {p1}  ($\\sigma_D^2$)",
        "Dz_0_0_0": f"Dz within {p0}",
        "Dz_0_1_1": f"Dz: {p0} D with {p1} z",
        "Dz_1_1_1": f"Dz within {p1}",
        "pi2_0_0_1_1": f"$\\pi_2$: {p0} × {p1} diversity",
        "pi2_0_1_0_1": f"$\\pi_2$: {p0}–{p1} cross term",
        "pi2_1_1_1_1": f"$\\pi_2$ within {p1}",
    }

    extra = None
    if args.extra_obs:
        elabel, epath = args.extra_obs.split("=", 1)
        with open(epath, "rb") as fh:
            edata = pickle.load(fh)
        if [tuple(b) for b in edata["bins"]] != [tuple(b) for b in real["bins"]]:
            raise SystemExit("--extra-obs uses different r bins than --real-ld-pkl")
        extra = (elabel, edata, list(edata["stats"][0]))

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    for ax, st in zip(axes.ravel(), STATS):
        k = stat_names.index(st)
        m = np.array([real["means"][b][k] for b in range(n_bins)])
        se = np.array([np.sqrt(real["varcovs"][b][k, k]) for b in range(n_bins)])
        ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color="red", alpha=0.15, lw=0)
        ax.plot(x, m, color="red", lw=2, marker="o", ms=3)
        if extra is not None:
            _, ed, en = extra
            ke = en.index(st)
            me = np.array([ed["means"][b][ke] for b in range(n_bins)])
            see = np.array([np.sqrt(ed["varcovs"][b][ke, ke]) for b in range(n_bins)])
            ax.fill_between(x, me - 1.96 * see, me + 1.96 * see, color="black", alpha=0.12, lw=0)
            ax.plot(x, me, color="black", lw=2, ls="--", marker="s", ms=3)
        for j, (label, _, th) in enumerate(fits):
            y = np.array([th[b][th_names.index(st)] for b in range(n_bins)])
            ax.plot(x, y, color=COLORS[j], lw=1.8)
        if args.mark_r is not None:
            ax.axvline(args.mark_r, color="gray", ls=":", lw=1.5)
        ax.set_xscale("log")
        if not st.startswith("pi2"):
            ax.set_yscale("log")
        if st in ylims_in:
            ax.set_ylim(*ylims_in[st])
        ylims_out[st] = list(ax.get_ylim())
        ax.set_title(titles[st], fontsize=10)
        ax.set_xlabel("r (recombination fraction)", fontsize=8)
        ax.tick_params(labelsize=8)

    handles = [Line2D([], [], color="red", lw=2, marker="o", ms=3, label=args.real_ld_label),
               Patch(color="red", alpha=0.15, label=f"{args.real_ld_label} 95% CI")]
    if extra is not None:
        handles += [Line2D([], [], color="black", lw=2, ls="--", marker="s", ms=3, label=extra[0]),
                    Patch(color="black", alpha=0.12, label=f"{extra[0]} 95% CI")]
    handles += [Line2D([], [], color=COLORS[j], lw=1.8, label=f"{label} best fit") for j, (label, _, _) in enumerate(fits)]
    if args.mark_r is not None:
        handles.append(Line2D([], [], color="gray", ls=":", lw=1.5,
                              label=args.mark_r_label or f"r = {args.mark_r:g}"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3), frameon=False, fontsize=10)

    ptxt = "\n".join(f"{label}: " + "  ".join(f"{n}={p[n]:.3g}" for n in names) for label, p, _ in fits)
    fig.suptitle((args.title or f"LD decay — observed vs. fitted models ({cfg['demographic_model']})") + "\n" + ptxt, fontsize=10)
    n_leg_rows = -(-len(handles) // min(len(handles), 3))
    fig.tight_layout(rect=(0, 0.025 * n_leg_rows + 0.015, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    if args.out.suffix != ".png":
        fig.savefig(args.out.with_suffix(".png"), dpi=110)
    plt.close(fig)
    if args.save_ylims:
        args.save_ylims.write_text(json.dumps(ylims_out, indent=1))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
