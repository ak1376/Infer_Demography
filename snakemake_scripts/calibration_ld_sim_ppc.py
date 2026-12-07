#!/usr/bin/env python3
"""
Simulation-based LD calibration check (posterior-predictive), the LD analogue
of calibration_ppc.py: do LD decay curves computed from the calibration
replicates (simulated at the fitted parameters, with BGS) bracket the real
data's LD decay curves?

Inputs: <calibration-dir>/replicate_*/ld/means.varcovs.pkl (written by
calibration_ld_replicate.py) and the real means.varcovs.pkl. Both are
moments.LD.Parsing.bootstrap_data output: one vector of sigma_d^2-normalized
LD stats per r-bin (normalized by pi2 in the first population).

Writes to --out-dir:
  calibration_ld_sim_ppc.png   one panel per LD statistic: real curve (with
                               its 95% CI) vs. the replicates' median and
                               2.5-97.5% range, against r
  calibration_ld_sim_ppc.csv   per statistic x r-bin: real value, replicate
                               quantiles, percentile of real among replicates
  calibration_ld_sim_ppc_summary.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATS = ["DD_0_0", "DD_0_1", "DD_1_1",
         "Dz_0_0_0", "Dz_0_1_1", "Dz_1_1_1",
         "pi2_0_0_1_1", "pi2_0_1_0_1", "pi2_1_1_1_1"]
REAL_C, SIM_C, INK, MUTED = "#1E1E1E", "#3A6EA5", "#1E1E1E", "#5A5A5A"


def _titles(p0, p1):
    return {
        "DD_0_0": f"LD within {p0}  ($\\sigma_D^2$)",
        "DD_0_1": f"LD shared by {p0} & {p1}",
        "DD_1_1": f"LD within {p1}  ($\\sigma_D^2$)",
        "Dz_0_0_0": f"Dz within {p0}",
        "Dz_0_1_1": f"Dz: {p0} D with {p1} z",
        "Dz_1_1_1": f"Dz within {p1}",
        "pi2_0_0_1_1": f"$\\pi_2$: {p0} × {p1} diversity",
        "pi2_0_1_0_1": f"$\\pi_2$: {p0}–{p1} cross term",
        "pi2_1_1_1_1": f"$\\pi_2$ within {p1}",
    }


def _load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--calibration-dir", required=True, type=Path)
    ap.add_argument("--real-ld-pkl", required=True, type=Path)
    ap.add_argument("--r-bins", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    import moments
    cfg = json.loads(a.config.read_text())
    pops = list(cfg["num_samples"].keys())
    names = moments.LD.Util.moment_names(len(pops))[0]
    idx = {s: names.index(s) for s in STATS}

    real = _load(a.real_ld_pkl)
    nb = len(real["means"]) - 1                      # last entry = heterozygosity
    real_m = np.array([real["means"][k] for k in range(nb)])
    real_se = np.array([np.sqrt(np.diag(real["varcovs"][k])) for k in range(nb)])

    reps = sorted(a.calibration_dir.glob("replicate_*/ld/means.varcovs.pkl"),
                  key=lambda p: int(p.parent.parent.name.split("_")[1]))
    if not reps:
        raise SystemExit(f"no replicate_*/ld/means.varcovs.pkl under {a.calibration_dir}")
    sims = np.array([[_load(p)["means"][k] for k in range(nb)] for p in reps])  # rep x bin x stat

    edges = np.array([float(x) for x in a.r_bins.split(",")])[: nb + 1]
    lo = np.where(edges[:-1] > 0, edges[:-1], edges[1] / 2)
    r = np.sqrt(lo * edges[1:])                     # geometric bin centre

    rows = []
    for s in STATS:
        j = idx[s]
        for k in range(nb):
            col = sims[:, k, j]
            rows.append(dict(stat=s, bin=k, r=r[k], real=real_m[k, j], real_se=real_se[k, j],
                             sim_q025=np.quantile(col, .025), sim_median=np.median(col),
                             sim_q975=np.quantile(col, .975),
                             percentile=100 * np.mean(col < real_m[k, j])))
    df = pd.DataFrame(rows)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_dir / "calibration_ld_sim_ppc.csv", index=False)

    titles = _titles(*(pops + ["pop1", "pop2"])[:2])
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5))
    for ax, s in zip(axes.ravel(), STATS):
        d = df[df.stat == s]
        log_y = not s.startswith("pi2")   # LD stats span decades; pi2 is ~flat
        real_lo = d.real - 1.96 * d.real_se
        real_hi = d.real + 1.96 * d.real_se
        sim_lo = d.sim_q025
        if log_y:
            # floor non-positive values so bands stay drawable on a log axis
            vals = np.concatenate([d.real, d.sim_median, d.sim_q975, real_hi])
            floor = 0.5 * vals[vals > 0].min()
            real_lo = np.maximum(real_lo, floor)
            sim_lo = np.maximum(sim_lo, floor)
        ax.fill_between(d.r, sim_lo, d.sim_q975, color=SIM_C, alpha=0.22, lw=0)
        ax.plot(d.r, d.sim_median, color=SIM_C, lw=2)
        ax.fill_between(d.r, real_lo, real_hi, color=REAL_C, alpha=0.10, lw=0)
        ax.plot(d.r, d.real, color=REAL_C, lw=1.6, ls="--", marker="o", ms=3.5)
        if log_y:
            ax.set_yscale("log")
        if s in ("DD_0_0", "Dz_0_0_0", "pi2_0_0_1_1"):
            ax.set_ylabel("log scale" if log_y else "linear scale", fontsize=8.5, color=MUTED)
        out = d[(d.percentile <= 2.5) | (d.percentile >= 97.5)]
        ax.set_title(f"{titles[s]}\nreal outside 95% band in {len(out)}/{nb} bins",
                     fontsize=9.5, color=INK)
        ax.set_xscale("log")
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("r (recombination fraction between SNP pairs)", fontsize=8.5, color=MUTED)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Line2D([], [], color=REAL_C, ls="--", marker="o", ms=3.5, label="real data"),
        Patch(color=REAL_C, alpha=0.10, label="real 95% CI (bootstrap over windows)"),
        Line2D([], [], color=SIM_C, lw=2, label=f"simulations: median of {len(reps)} replicates"),
        Patch(color=SIM_C, alpha=0.22, label="simulations: 2.5–97.5% range")],
        loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(a.title or "LD calibration check", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(a.out_dir / "calibration_ld_sim_ppc.png", dpi=200)

    summary = dict(title=a.title, n_replicates=len(reps), n_bins=nb,
                   replicates=[p.parent.parent.name for p in reps],
                   bins_outside_95=({s: int(((df.stat == s) & ((df.percentile <= 2.5) |
                                                               (df.percentile >= 97.5))).sum())
                                     for s in STATS}))
    (a.out_dir / "calibration_ld_sim_ppc_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["bins_outside_95"], indent=1))
    print(f"saved {a.out_dir / 'calibration_ld_sim_ppc.png'}")


if __name__ == "__main__":
    main()
