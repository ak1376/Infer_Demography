"""
Step 2 of the simulation study: simulate one parameter set with msprime and make its SFS.

  - the model's demes graph (scripts/models.py) at results/<model>/sims/params.json[i];
  - ZI Chr2R region with the sex-averaged genetic map (the one the real LD was binned with);
  - n_haploids haploid ZI genomes (as the real flies), diploid time scale;
  - mutation rate = mutation_rate x kept fraction (0.775 for ZI), so the simulation has
    as many SNPs as the filtered real SFS;
  - SFS: unfolded, a fraction p_misid of the SNPs flipped (wrong ancestral allele,
    as in the real data), projected to `projection` chromosomes.

Writes to results/<model>/sims/replicate_<i>/:
  true_params.json, tree_sequence.trees (for the LD step), sfs.pkl

Usage: python sim_msprime.py --index i
"""
import argparse
import json
import sys
import time

import moments
import msprime
import numpy as np

from ld_data import REPO_ROOT
from models import MODELS
from sims_common import load_config, sims_dir, replicate_dir, kept_fraction, repo_path, save_pkl

sys.path.insert(0, str(REPO_ROOT))
from src.bgs_intervals import _rate_map_from_genetic_map  # noqa: E402


def flip_misid(afs: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Each SNP's derived count k becomes n - k with probability p (wrong ancestral allele)."""
    afs = np.asarray(afs, dtype=float).round().astype(np.int64)
    n = len(afs) - 1
    out = afs.copy()
    for k in range(1, n):
        moved = rng.binomial(afs[k], p)
        out[k] -= moved
        out[n - k] += moved
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    i = ap.parse_args().index

    cfg = load_config()
    params = json.loads((sims_dir(cfg) / "params.json").read_text())[i]
    model, names = MODELS[cfg["model"]]
    rep = replicate_dir(cfg, i)
    rep.mkdir(parents=True, exist_ok=True)

    graph = model({n: params[n] for n in names})
    demography = msprime.Demography.from_demes(graph)
    rate_map = _rate_map_from_genetic_map(str(repo_path(cfg["genetic_map"])), cfg["region"])
    kept = kept_fraction(cfg)
    mu = float(cfg["mutation_rate"]) * kept
    seeds = np.random.default_rng([int(cfg["seed"]), 1, i]).integers(1, 2**31 - 1, size=3)

    t0 = time.time()
    ts = msprime.sim_ancestry(
        samples=[msprime.SampleSet(int(cfg["n_haploids"]), population="ZI", ploidy=1)],
        demography=demography,
        recombination_rate=rate_map,
        random_seed=int(seeds[0]),
    )
    t1 = time.time()
    ts = msprime.sim_mutations(ts, rate=mu, random_seed=int(seeds[1]))
    ts.dump(str(rep / "tree_sequence.trees"))
    print(f"replicate {i}: {ts.num_trees:,} trees, {ts.num_sites:,} sites; "
          f"ancestry {t1 - t0:.0f} s, mutations {time.time() - t1:.0f} s")

    zi = [p.id for p in ts.populations() if (p.metadata or {}).get("name") == "ZI"][0]
    afs = ts.allele_frequency_spectrum(sample_sets=[ts.samples(population=zi)],
                                       polarised=True, span_normalise=False, mode="site")
    afs = flip_misid(afs, float(params["p_misid"]), np.random.default_rng(int(seeds[2])))
    sfs = moments.Spectrum(afs).project([int(cfg["projection"])])

    # The fits use the real data's effective length: region length x kept fraction,
    # with the unscaled mutation rate (the same theta as the simulation).
    L_eff = (int(cfg["region"][1]) - int(cfg["region"][0]) + 1) * kept
    save_pkl({"sfs": sfs, "n_haploids": int(cfg["n_haploids"]), "sequence_length": L_eff,
              "mutation_rate": float(cfg["mutation_rate"]), "simulated_mutation_rate": mu},
             rep / "sfs.pkl")
    (rep / "true_params.json").write_text(json.dumps(params, indent=1))
    print(f"SFS: {afs[1:-1].sum():,.0f} SNPs; projected to {cfg['projection']}: "
          f"{float(sfs.S()):,.0f} -> {rep}")


if __name__ == "__main__":
    main()
