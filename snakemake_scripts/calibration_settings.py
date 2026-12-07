#!/usr/bin/env python3
"""
Write <calibration set>/simulation_settings.json: what the calibration
replicates of one set of real-data estimates are simulated with.

A calibration set is either a trained model's real-data prediction
(predictions_<model_key>.json, {"predictions": {...}}) or a moments / dadi /
Moments-LD best fit (best_fit.pkl, best_params = restarts sorted best first).

Recorded: the parameters, the simulator (the config's engine), the BGS
coverage (slim only) and where each came from. rule calibration_simulate
reads the parameters and coverage from this file, so it is the single record
of what the replicates are.

Coverage (--coverage, slim only):
  predicted  bgs_target_coverage_frac from the trained model's predictions
             (engine fits: from --coverage-predictions, a trained model's
             predictions for the same data)
  random     drawn per replicate from selection.coverage_percent (as training)
  <number>   a fixed percent, e.g. 15

Guard: if the folder already holds replicates (replicate_*/meta.json) made
with other parameters, simulator or coverage, this stops with an error
instead of letting new replicates mix with old ones.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pickle
import sys
from pathlib import Path


def _estimates(path: Path) -> dict:
    if path.suffix == ".pkl":
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        p = d["best_params"]
        p = p[0] if isinstance(p, list) else p          # restarts, best first
        return {k: float(v) for k, v in p.items()}
    d = json.loads(path.read_text())
    p = d.get("predictions") or d.get("best_params")
    if not isinstance(p, dict):
        raise SystemExit(f"{path}: no 'predictions' or 'best_params' dict")
    return {k: float(v) for k, v in p.items()}


def _close(a, b, rtol=1e-9):
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--estimates", required=True, type=Path,
                    help="predictions_<model_key>.json or <fit>/best_fit.pkl")
    ap.add_argument("--source", required=True, help="model key or engine fit name")
    ap.add_argument("--variant", default=None, help="modeling variant (trained models)")
    ap.add_argument("--coverage", default="predicted",
                    help="predicted | random | <percent> (slim only)")
    ap.add_argument("--coverage-predictions", type=Path, default=None,
                    help="engine fits with --coverage predicted: a trained model's predictions to read it from")
    ap.add_argument("--observed-sfs", default=None, help="recorded only")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    cfg = json.loads(a.config.read_text())
    engine = cfg["engine"]
    est = _estimates(a.estimates)
    params = {k: est[k] for k in sorted(est) if k != "bgs_target_coverage_frac"}

    if engine != "slim":
        coverage, cov_src = None, f"no BGS ({engine})"
    elif a.coverage == "predicted":
        src = a.coverage_predictions or a.estimates
        frac = _estimates(src).get("bgs_target_coverage_frac") if src.suffix == ".json" else None
        if frac is None:
            raise SystemExit(f"no bgs_target_coverage_frac in {src}; use calibration_coverage=random "
                             f"or a percent")
        coverage, cov_src = round(100 * frac, 2), f"bgs_target_coverage_frac in {src}"
    elif a.coverage == "random":
        coverage, cov_src = "random", "drawn per replicate from selection.coverage_percent"
    else:
        coverage, cov_src = round(float(a.coverage), 2), f"set by calibration_coverage={a.coverage}"

    # Guard against mixing with replicates made from other settings.
    for meta in sorted(a.out.parent.glob("replicate_*/meta.json")):
        m = json.loads(meta.read_text())
        problems = []
        if m.get("engine") != engine:
            problems.append(f"engine {m.get('engine')} != {engine}")
        mp = m.get("params", {})
        if set(mp) != set(params) or not all(_close(mp[k], params[k]) for k in params):
            problems.append(f"parameters {mp} != {params}")
        if engine == "slim" and coverage != "random" and m.get("coverage_percent") is not None \
                and not _close(float(m["coverage_percent"]), float(coverage), rtol=1e-3):
            problems.append(f"coverage {m['coverage_percent']} != {coverage}")
        if problems:
            raise SystemExit(f"{a.out.parent} already has replicates made with other settings "
                             f"({meta}): " + "; ".join(problems) +
                             ". Move or delete that folder first.")

    settings = {
        "source": a.source,
        "variant": a.variant,
        "estimates_file": str(a.estimates),
        "parameters": params,
        "sim_engine": engine,
        "coverage_percent": coverage,
        "coverage_source": cov_src,
        "replicate_seeds": "config seed + 1,000,000 + replicate index",
        "config_seed": cfg.get("seed"),
        "experiment_config": str(a.config),
        "demographic_model": cfg.get("demographic_model"),
        "mutation_rate": cfg.get("mutation_rate"),
        "num_samples": cfg.get("num_samples"),
        "selection": cfg.get("selection") if engine == "slim" else None,
        "observed_sfs": a.observed_sfs,
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(settings, indent=2))
    print(f"{a.out}: {a.source}, {engine}, coverage {coverage}")


if __name__ == "__main__":
    sys.exit(main())
