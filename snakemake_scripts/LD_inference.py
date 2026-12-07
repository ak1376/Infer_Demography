#!/usr/bin/env python3
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# Project root, resolved relative to this file (not hardcoded)
ROOT = Path(__file__).resolve().parents[1]

# IMPORTANT: add the *project root* to sys.path, NOT src/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Now src is a top-level package and we can import from it
from src.MomentsLD_inference import (
    run_momentsld_inference,
    aggregate_ld_statistics,
    load_sampled_params,
    load_config,
    DEFAULT_R_BINS,
    create_comparison_plot,
)


def _parse_args():
    p = argparse.ArgumentParser(
        "Aggregate LD stats, make comparison PDF, run Moments-LD optimisation"
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "Simulation run directory, e.g. experiments/<MODEL>/simulations/<sid>. "
            "Optional for *real data* mode when there is no simulation and thus "
            "no sampled_params.pkl."
        ),
    )
    p.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help=(
            "experiments/<MODEL>/inferences/sim_<sid>/MomentsLD or analogous "
            "path for real data"
        ),
    )
    p.add_argument("--config-file", required=True, type=Path)
    p.add_argument(
        "--fallback-ld-dir",
        type=Path,
        default=None,
        help=(
            "Optional fallback MomentsLD directory. For any window missing "
            "from --output-root/LD_stats/, the pkl is sourced from here instead. "
            "Use to mix unpruned and pruned windows in one optimization."
        ),
    )
    p.add_argument(
        "--r-bins",
        type=str,
        default=None,
        help="Comma-separated r-bin edges. If omitted, uses DEFAULT_R_BINS",
    )
    p.add_argument(
        "--skip-optimize",
        action="store_true",
        help="Stop after aggregation + comparison PDF; do not run the NLopt optimisation.",
    )
    p.add_argument(
        "--real-data",
        action="store_true",
        help=(
            "Explicitly mark this as a real-data (not simulation) run. Real-data "
            "rules pass --run-dir pointing at a stable 'run context' directory "
            "purely so load_sampled_params(required=False) fails gracefully -- "
            "--run-dir being set is NOT a reliable simulation-vs-real-data signal "
            "on its own, so this flag is required to correctly gate "
            "diagonal_only_varcov (real data always drops off-diagonal empirical "
            "varcov terms, regardless of the config; simulation mode instead "
            "follows experiment_config['ld_diagonal_only_varcov'] (default false, "
            "i.e. full covariance)."
        ),
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "Where to write best_fit.pkl (and its own comparison PDF/profile plots). "
            "Defaults to --output-root. Set this to a per-restart directory "
            "(e.g. runs/run_<sid>_<opt>/inferences/MomentsLD) when doing multi-start "
            "optimization — --output-root stays the shared aggregation directory "
            "(LD_stats/, means.varcovs.pkl) so aggregation is computed once and reused."
        ),
    )
    p.add_argument(
        "--opt-seed",
        type=int,
        default=None,
        help="Start-point seed (experiment_config['opt_seed']), set by Snakemake's {opt} wildcard.",
    )
    p.add_argument(
        "--max-r",
        type=float,
        default=None,
        help=(
            "Fit only the r bins whose upper edge is <= this (experiment config "
            "'ld_max_r'). Means/varcovs on disk keep every bin; the cut is made "
            "in memory just before optimisation. Default: all bins."
        ),
    )
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p.parse_args()


def main():
    a = _parse_args()
    logging.basicConfig(
        level=logging.WARNING - 10 * min(a.verbose, 2),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(a.config_file)
    if a.opt_seed is not None:
        cfg["opt_seed"] = a.opt_seed

    results_dir = a.results_dir if a.results_dir is not None else a.output_root
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Decide whether we're in "simulation mode" or "real data mode".
    # --real-data is the authoritative signal (see its help text) -- --run-dir
    # being non-None does NOT imply simulation mode, since real-data rules
    # also pass --run-dir (pointing at a stable "run context" directory)
    # purely so load_sampled_params(required=False) below fails gracefully.
    # ------------------------------------------------------------------
    if a.real_data:
        # Real data mode: no sampled parameters exist.
        # Off-diagonal empirical varcov terms are always dropped here (see
        # aggregate_ld_statistics), regardless of any other setting.
        logging.info("Real data mode (--real-data): not loading sampled_params.")
        sampled_params = None
        diagonal_only_varcov = True
    else:
        # Simulation mode: try to load sampled_params from the sim dir
        logging.info(f"Simulation mode: loading sampled_params from {a.run_dir}")
        sampled_params = (
            load_sampled_params(a.run_dir, required=False)
            if a.run_dir is not None
            else None
        )
        diagonal_only_varcov = bool(cfg.get("ld_diagonal_only_varcov", False))

    # r-bins to use for both comparison PDF and optimisation
    if a.r_bins:
        r_vec = np.array([float(x) for x in a.r_bins.split(",")], float)
    else:
        r_vec = DEFAULT_R_BINS

    # ensure output root exists
    a.output_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) aggregate LD pickles → means/varcovs/bootstrap_sets
    #    (assumes LD_stats/*.pkl live under output_root/LD_stats)
    #    Real data mode always retains only the variances (diagonal) of the
    #    empirical varcov matrix; simulation mode follows
    #    experiment_config['ld_diagonal_only_varcov'] (default full covariance).
    # ------------------------------------------------------------------
    empirical_data = aggregate_ld_statistics(
        a.output_root,
        fallback_ld_root=a.fallback_ld_dir,
        diagonal_only_varcov=diagonal_only_varcov,
        seed=int(cfg.get("seed", 42)),
    )

    # ------------------------------------------------------------------
    # 2) empirical vs theoretical PDF (skips if exists)
    # ------------------------------------------------------------------
    plot_file = a.output_root / "empirical_vs_theoretical_comparison.pdf"
    create_comparison_plot(cfg, sampled_params, empirical_data, r_vec, plot_file)

    # ------------------------------------------------------------------
    # 3) custom NLopt L-BFGS optimisation (skips if best_fit.pkl exists)
    # ------------------------------------------------------------------
    if not a.skip_optimize:
        if a.max_r is not None:
            empirical_data, r_vec = _truncate_r_bins(empirical_data, r_vec, a.max_r)
        run_momentsld_inference(cfg, empirical_data, results_dir, r_vec, sampled_params)


def _truncate_r_bins(mv, r_bins, max_r):
    """Keep the r bins whose upper edge is <= max_r (same cut as
    src/MomentsLD_real_data.py --max-r). means/varcovs hold one entry per r
    bin plus a final heterozygosity entry; keep the first n_keep bins + that
    one. Returns a new dict and edge array; the inputs are not modified."""
    n_bins = r_bins.size - 1
    if len(mv["means"]) != n_bins + 1 or len(mv["varcovs"]) != n_bins + 1:
        raise ValueError(
            f"{len(mv['means'])} means for {n_bins} r bins (expected {n_bins + 1}); "
            "--r-bins doesn't match these LD stats"
        )
    n_keep = int(np.sum(r_bins[1:] <= max_r * (1 + 1e-9)))
    if n_keep < 1:
        raise ValueError(f"--max-r {max_r} keeps no r bins")
    out = dict(mv)
    out["means"] = list(mv["means"][:n_keep]) + [mv["means"][-1]]
    out["varcovs"] = list(mv["varcovs"][:n_keep]) + [mv["varcovs"][-1]]
    if "bins" in mv:
        out["bins"] = list(mv["bins"][:n_keep])
    r_bins = r_bins[: n_keep + 1]
    logging.warning("--max-r %g: fitting %d of %d r bins (edges %s)",
                    max_r, n_keep, n_bins, ",".join(f"{x:g}" for x in r_bins))
    return out, r_bins


if __name__ == "__main__":
    main()
