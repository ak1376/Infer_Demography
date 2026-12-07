#!/usr/bin/env python3
"""
Overlay several simulation-based LD calibration checks (e.g. neutral vs. BGS
replicates) against the real LD decay curves: the LD analogue of
compare_calibration_ppc.py.

Reads each set's ppc/calibration_ld_sim_ppc.csv (written by
calibration_ld_sim_ppc.py), so nothing is recomputed. All sets must have been
run against the same real means.varcovs.pkl and r-bins; the real curve is
taken from the first set and checked against the others.

One panel per LD statistic: real curve (with its 95% CI) and, per set, the
replicates' median and 2.5-97.5% range. sigma_D^2 and Dz panels use a log
y-axis; pi2 panels stay linear.

Usage:
  python snakemake_scripts/compare_calibration_ld_ppc.py \
    --config config_files/experiment_config_IM_both_grow_from_ancestor.json \
    --set neutral=<calib_dir_A> --set BGS=<calib_dir_B> --out <out.png>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

STATS = ["DD_0_0", "DD_0_1", "DD_1_1",
         "Dz_0_0_0", "Dz_0_1_1", "Dz_1_1_1",
         "pi2_0_0_1_1", "pi2_0_1_0_1", "pi2_1_1_1_1"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
REAL_C, MUTED = "#d62728", "#5A5A5A"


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--set", action="append", required=True,
                    help="label=calibration_dir (repeatable); reads <dir>/ppc/calibration_ld_sim_ppc.csv")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    p0, p1 = (list(cfg["num_samples"].keys()) + ["pop1", "pop2"])[:2]
    titles = _titles(p0, p1)

    sets = []
    for spec in a.set:
        label, d = spec.split("=", 1)
        d = Path(d)
        df = pd.read_csv(d / "ppc" / "calibration_ld_sim_ppc.csv")
        summ = json.loads((d / "ppc" / "calibration_ld_sim_ppc_summary.json").read_text())
        sets.append(dict(label=label, df=df, n=summ["n_replicates"]))

    ref = sets[0]["df"]
    for s in sets[1:]:
        m = ref.merge(s["df"], on=["stat", "bin"], suffixes=("", "_o"))
        if len(m) != len(ref) or not np.allclose(m.real, m.real_o) or not np.allclose(m.r, m.r_o):
            raise SystemExit(f"set '{s['label']}' was run against different real LD / r-bins "
                             f"than '{sets[0]['label']}'")

    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5))
    summary = {}
    for ax, st in zip(axes.ravel(), STATS):
        log_y = not st.startswith("pi2")
        real = ref[ref.stat == st].sort_values("bin")
        r = real.r.to_numpy()
        real_lo = (real.real - 1.96 * real.real_se).to_numpy()
        real_hi = (real.real + 1.96 * real.real_se).to_numpy()
        per = [s["df"][s["df"].stat == st].sort_values("bin") for s in sets]

        floor = None
        if log_y:  # floor non-positive values so bands stay drawable
            vals = np.concatenate([real.real, real_hi] + [d.sim_median for d in per]
                                  + [d.sim_q975 for d in per])
            floor = 0.5 * vals[vals > 0].min()
            real_lo = np.maximum(real_lo, floor)

        lines = []
        for j, (s, d) in enumerate(zip(sets, per)):
            lo = d.sim_q025.to_numpy()
            if log_y:
                lo = np.maximum(lo, floor)
            ax.fill_between(r, lo, d.sim_q975, color=COLORS[j], alpha=0.22, lw=0)
            ax.plot(r, d.sim_median, color=COLORS[j], lw=2)
            n_out = int(((d.percentile <= 2.5) | (d.percentile >= 97.5)).sum())
            summary.setdefault(st, {})[s["label"]] = n_out
            lines.append(f"{s['label']} {n_out}")
        ax.fill_between(r, real_lo, real_hi, color=REAL_C, alpha=0.12, lw=0)
        ax.plot(r, real.real, color=REAL_C, lw=1.6, ls="--", marker="o", ms=3.5, zorder=5)

        ax.set_title(f"{titles[st]}\nreal outside 95% band: " + ", ".join(lines)
                     + f" (of {len(r)} bins)", fontsize=9.5)
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        if st in ("DD_0_0", "Dz_0_0_0", "pi2_0_0_1_1"):
            ax.set_ylabel("log scale" if log_y else "linear scale", fontsize=8.5, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("r (recombination fraction between SNP pairs)", fontsize=8.5, color=MUTED)

    handles = [Line2D([], [], color=REAL_C, ls="--", marker="o", ms=3.5, label="real data"),
               Patch(color=REAL_C, alpha=0.12, label="real 95% CI")]
    for j, s in enumerate(sets):
        handles += [Line2D([], [], color=COLORS[j], lw=2, label=f"{s['label']}: median of {s['n']} sims"),
                    Patch(color=COLORS[j], alpha=0.22, label=f"{s['label']}: 2.5–97.5% range")]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6),
               frameon=False, fontsize=9)
    fig.suptitle(a.title or f"LD calibration comparison — {cfg.get('demographic_model', '')}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    plt.close(fig)
    a.out.with_suffix(".json").write_text(json.dumps(
        {"bins_outside_95": summary, "sets": {s["label"]: spec.split("=", 1)[1]
                                              for s, spec in zip(sets, a.set)}}, indent=2))
    print(f"Saved {a.out} and {a.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
