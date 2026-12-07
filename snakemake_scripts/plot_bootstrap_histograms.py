#!/usr/bin/env python3
"""
Histograms of the parametric-bootstrap predictions (plotting code:
src.plotting_helpers.plot_bootstrap_histograms).

Reads predictions.csv and bootstrap_summary.json (summarize_calibration_bootstrap.py)
and writes the figure. rule boot_plot_histograms runs it; by hand:
    python snakemake_scripts/plot_bootstrap_histograms.py \
        --predictions <boot_out>/predictions.csv \
        --summary     <boot_out>/bootstrap_summary.json \
        --out         <boot_out>/bootstrap_histograms.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plotting_helpers import plot_bootstrap_histograms  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model-label", default="XGBoost")
    a = ap.parse_args()

    preds = pd.read_csv(a.predictions, index_col=0)
    summary = json.loads(a.summary.read_text())["parameters"]
    print(plot_bootstrap_histograms(preds, summary, a.out, model_label=a.model_label))


if __name__ == "__main__":
    main()
