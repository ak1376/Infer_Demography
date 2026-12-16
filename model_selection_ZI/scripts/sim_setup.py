"""
Step 1 of the simulation study: draw every simulation's parameters from the prior
(config.yaml bounds, all log-uniform), plus
p_misid log-uniform from sim_p_misid, and write

  results/<model>/sims/params.json       [{"N_ANC": ..., ..., "p_misid": ...}, ...]
  results/<model>/sims/sim_config.json   settings the pipeline's LD scripts read

Usage: python sim_setup.py
"""
import json

import numpy as np

from models import MODELS
from sims_common import load_config, sims_dir, model_bounds, draw, repo_path


def main():
    cfg = load_config()
    _, names = MODELS[cfg["model"]]
    bounds = model_bounds(cfg, names, with_misid=False)
    rng = np.random.default_rng([int(cfg["seed"]), 0])
    lo, hi = (float(x) for x in cfg["sim_p_misid"])
    params = []
    for _ in range(int(cfg["n_sims"])):
        p = draw(bounds, cfg.get("uniform", []), rng)
        p["p_misid"] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
        params.append(p)

    out = sims_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params, indent=1))

    # What src/windowing.materialize_full_vcf and src/LD_stats.compute_ld_window
    # read from an experiment config.
    sim_cfg = {
        "num_samples": {"ZI": int(cfg["n_haploids"])},
        "sample_ploidy": 1,
        "use_gpu_ld": False,
        "seed": int(cfg["seed"]),
        "recombination": {"type": "map", "file": str(repo_path(cfg["genetic_map"])),
                          "region": [int(x) for x in cfg["region"]]},
    }
    (out / "sim_config.json").write_text(json.dumps(sim_cfg, indent=1))
    print(f"{len(params)} parameter sets -> {out / 'params.json'}")


if __name__ == "__main__":
    main()
