#!/usr/bin/env python3
"""
Split simulation IDs into resource tiers before any simulation runs.

Only used when the experiment config has a "sim_resource_tiers" list; configs
without it never call this script and keep the single-array submission.

Each draw's parameters are reproduced exactly as src.simulation does it
(rng seeded with seed + sim_id, then sample_params on cfg["priors"]), so the
tiering costs nothing and needs no existing simulation outputs. A draw's cost
is the largest population size among parameters whose name starts with "N_".

Config example (tiers are checked in order; the last one has no max_N):
  "sim_resource_tiers": [
    {"max_N": 100000, "mem": "16G", "time": "1-00:00:00"},
    {"max_N": 300000, "mem": "48G", "time": "2-00:00:00"},
    {"mem": "96G", "time": "5-00:00:00"}
  ]

Writes one ID file per non-empty tier to --out-dir and prints, per tier,
a tab-separated line: <tier_index> <mem> <time> <n_ids> <id_file>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Force this repo first: an inherited PYTHONPATH can carry another project's
# "src" package (e.g. Demographic_Inference) that would otherwise win.
sys.path = [str(ROOT)] + [p for p in sys.path if p != str(ROOT)]

from src.simulation import sample_params


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    cli.add_argument("--experiment-config", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    args = cli.parse_args()

    cfg = json.loads(args.experiment_config.read_text())
    tiers = cfg.get("sim_resource_tiers")
    if not tiers:
        sys.exit("config has no sim_resource_tiers")
    if "max_N" in tiers[-1]:
        sys.exit("the last sim_resource_tiers entry must have no max_N (catch-all)")
    if cfg.get("seed") is None:
        sys.exit("sim_resource_tiers needs a fixed 'seed' so draws can be reproduced")

    fixed = {k: v for k, v in cfg.get("fixed_parameters", {}).items()
             if isinstance(v, (int, float))}

    buckets: list[list[tuple[float, int]]] = [[] for _ in tiers]
    for sid in range(int(cfg["num_draws"])):
        rng = np.random.default_rng(int(cfg["seed"]) + sid)
        with contextlib.redirect_stdout(io.StringIO()):  # it prints [fixed] lines
            p = sample_params(cfg["priors"], rng=rng, fixed_params=fixed)
        n_max = max(v for k, v in p.items() if k.startswith("N_"))
        for i, t in enumerate(tiers):
            if "max_N" not in t or n_max <= float(t["max_N"]):
                buckets[i].append((n_max, sid))
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, (t, ids) in enumerate(zip(tiers, buckets)):
        f = args.out_dir / f"tier{i}.txt"
        # Most expensive first, so the long jobs start earliest.
        ids.sort(reverse=True)
        f.write_text("".join(f"{sid}\n" for _, sid in ids))
        if ids:
            print(f"{i}\t{t['mem']}\t{t['time']}\t{len(ids)}\t{f}")


if __name__ == "__main__":
    main()
