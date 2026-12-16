"""
Step 3b of the simulation study: keep only the variances of a simulation's LD
covariance matrices, as the real LD's were (real-data LD aggregation always keeps
the diagonal only), so simulated and real LD are fitted with the same likelihood.

Reads  results/<model>/sims/replicate_<i>/ld/means.varcovs.pkl
       (made by snakemake_scripts/calibration_ld_replicate.py)
Writes results/<model>/sims/replicate_<i>/ld/means.varcovs.diag.pkl

Usage: python sim_ld_diag.py --index i
"""
import argparse

import numpy as np

from sims_common import load_config, replicate_dir, load_pkl, save_pkl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    i = ap.parse_args().index
    ld = replicate_dir(load_config(), i) / "ld"
    mv = load_pkl(ld / "means.varcovs.pkl")
    # One population: the heterozygosity entry's variance comes back as a 0-d array.
    varcovs = [np.atleast_2d(np.asarray(V, dtype=float)) for V in mv["varcovs"]]
    mv = {**mv, "varcovs": [np.diag(np.diag(V)) for V in varcovs]}
    save_pkl(mv, ld / "means.varcovs.diag.pkl")
    print(f"{len(varcovs)} entries, variances only -> {ld / 'means.varcovs.diag.pkl'}")


if __name__ == "__main__":
    main()
