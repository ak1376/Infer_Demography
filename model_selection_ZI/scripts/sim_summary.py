"""
Step 6 of the simulation study: one table of every dataset's fits.

results/<model>/sims/summary.csv, one row per dataset (real first, then each simulation):
  true_<p>          the simulated value (empty for the real data)
  ld_<p>, sfs_<p>   the best LD and SFS estimates (p_misid: SFS only), plus T_pulse
  ld_logL, sfs_logL
  ld_at_bound, sfs_at_bound      e.g. "N_recent:upper;w:lower" (empty = no bound hit)
  ld_sfs_log10_diff_<p>          |log10(LD estimate) - log10(SFS estimate)|: how far the
                                 two methods disagree (on the real data they disagree a lot)

results/<model>/sims/bound_hits.csv: for each method and parameter, how often the
simulations' best fits hit the lower and upper bound, next to whether the real fit did.

Usage: python sim_summary.py
"""
import csv
import json

import numpy as np

from models import MODELS
from sims_common import load_config, dataset_dir, fit_kind, sims_dir, replicate_dir, load_pkl


def main():
    cfg = load_config()
    _, names = MODELS[cfg["model"]]
    cols = names + ["T_pulse"]
    datasets = ["real"] + list(range(int(cfg["n_sims"])))

    rows = []
    for ds in datasets:
        row = {"dataset": ds}
        if ds != "real":
            true = json.loads((replicate_dir(cfg, ds) / "true_params.json").read_text())
            from fit_aggregate import derived
            true = {**true, **derived(true)}
            for p in cols + ["p_misid"]:
                row[f"true_{p}"] = true.get(p)
        fits = {}
        for m in ("ld", "sfs"):
            fit = load_pkl(dataset_dir(cfg, ds) / fit_kind(cfg, m) / "fit.pkl")
            fits[m] = {**fit["best_params"], **fit["derived"]}
            for p in cols + (["p_misid"] if m == "sfs" else []):
                row[f"{m}_{p}"] = fits[m][p]
            row[f"{m}_logL"] = fit["best_logL"]
            row[f"{m}_at_bound"] = ";".join(f"{k}:{v}" for k, v in fit["at_bound"].items())
        for p in cols:
            row[f"ld_sfs_log10_diff_{p}"] = abs(np.log10(fits["ld"][p]) - np.log10(fits["sfs"][p]))
        rows.append(row)

    out = sims_dir(cfg) / "summary.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")

    # How often the simulations hit each bound, next to the real fit.
    sims = rows[1:]
    hits = []
    for m in ("ld", "sfs"):
        for p in names + (["p_misid"] if m == "sfs" else []):
            entry = {"method": m, "parameter": p}
            for side in ("lower", "upper"):
                tag = f"{p}:{side}"
                n = sum(tag in r[f"{m}_at_bound"].split(";") for r in sims)
                entry[f"sims_{side}"] = f"{n}/{len(sims)}"
                entry[f"real_{side}"] = "yes" if tag in rows[0][f"{m}_at_bound"].split(";") else ""
            hits.append(entry)
    out2 = sims_dir(cfg) / "bound_hits.csv"
    with open(out2, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hits[0]))
        w.writeheader()
        w.writerows(hits)
    print(f"bound hits -> {out2}")


if __name__ == "__main__":
    main()
