#!/usr/bin/env python3
"""
LD statistics for one calibration replicate, computed the way the real data's
are, for the simulation-based LD calibration check.

For <calibration-dir>/replicate_<i>/tree_sequence.trees this:
  1. writes the whole tree sequence to one VCF with src.windowing.materialize_full_vcf:
     haploid samples paired into phased pseudo-diploids (as the real data),
     plus genetic_map.txt (the config's real map region, shifted to start at 0);
  2. cuts the SAME 100 kb windows the real data was cut into (bounds from
     --windows-json, in real chromosome coordinates; simulated position
     x == real position x + region start);
  3. computes LD stats per window with src.LD_stats.compute_ld_window in
     haplotype mode and the pipeline's r-bins, no pruning (as compute_ld_real);
  4. aggregates the windows with src.MomentsLD_inference.bootstrap_ld, as the
     real means.varcovs.pkl was made.

Writes replicate_<i>/ld/LD_stats/LD_stats_window_<w>.pkl and
replicate_<i>/ld/means.varcovs.pkl, then deletes the VCFs. Re-running skips
windows whose pkl exists, and the whole replicate if means.varcovs.pkl exists.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # ahead of any other "src" on the path


def _window_job(args):
    w, vcf_gz, samples, gmap, r_bins, cfg = args
    from src.LD_stats import compute_ld_window
    return w, compute_ld_window(
        window_index=w, vcf_gz=Path(vcf_gz), samples_file=Path(samples),
        rec_map_file=Path(gmap), r_bins=np.asarray(r_bins), config=cfg,
        use_genotypes=False,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--calibration-dir", required=True, type=Path)
    ap.add_argument("--replicate", required=True, type=int)
    ap.add_argument("--windows-json", required=True, type=Path,
                    help="written by run_ld_calibration.sh: real window bounds + region offset")
    ap.add_argument("--r-bins", default=None,
                    help="comma-separated r-bin edges (default: r_bins in --windows-json)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-windows", type=int, default=None, help="testing only")
    a = ap.parse_args()

    from src.windowing import materialize_full_vcf
    from src.MomentsLD_inference import bootstrap_ld

    cfg = json.loads(a.config.read_text())
    cfg = {**cfg, "use_gpu_ld": False}
    win = json.loads(a.windows_json.read_text())
    offset = int(win["region_start"])
    bounds = [(int(s), int(e)) for s, e in win["bounds"]]
    if a.max_windows:
        bounds = bounds[: a.max_windows]
    r_bins = [float(x) for x in (a.r_bins or win["r_bins"]).split(",")]
    if len(r_bins) < 2:
        raise SystemExit(f"need at least 2 r-bin edges, got {r_bins}")

    rep = a.calibration_dir / f"replicate_{a.replicate}"
    ts_path = rep / "tree_sequence.trees"
    ld = rep / "ld"
    means = ld / "means.varcovs.pkl"
    if means.exists() and not a.max_windows:
        print(f"{means} exists -> skipping")
        return
    if not ts_path.exists():
        raise SystemExit(f"no tree sequence at {ts_path}")
    stats_dir, vdir = ld / "LD_stats", ld / "windows"
    stats_dir.mkdir(parents=True, exist_ok=True)

    todo = [w for w in range(len(bounds))
            if not (stats_dir / f"LD_stats_window_{w}.pkl").exists()]
    print(f"replicate {a.replicate}: {len(bounds)} windows, {len(todo)} to compute")
    if todo:
        full = materialize_full_vcf(ts_path, vdir, cfg=cfg)
        chrom = subprocess.check_output(
            f"bcftools query -f '%CHROM\\n' '{full}' | head -n1", shell=True).decode().strip()
        jobs = []
        for w in todo:
            s, e = bounds[w]
            out = vdir / f"window_{w}.vcf.gz"
            subprocess.run(
                f"bcftools view -r {chrom}:{max(s - offset, 0)}-{e - offset} -O z -o '{out}' '{full}'",
                shell=True, check=True)
            jobs.append((w, str(out), str(vdir / "samples.txt"),
                         str(vdir / "genetic_map.txt"), r_bins, cfg))
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for w, stats in ex.map(_window_job, jobs):
                with open(stats_dir / f"LD_stats_window_{w}.pkl", "wb") as fh:
                    pickle.dump(stats, fh)
        shutil.rmtree(vdir, ignore_errors=True)

    if a.max_windows:
        return
    ld_stats = {}
    for p in stats_dir.glob("LD_stats_window_*.pkl"):
        with open(p, "rb") as fh:
            ld_stats[int(p.stem.split("_")[-1])] = pickle.load(fh)
    mv, _ = bootstrap_ld(ld_stats)
    with open(means, "wb") as fh:
        pickle.dump(mv, fh)
    print(f"aggregated {len(ld_stats)} windows -> {means}")


if __name__ == "__main__":
    main()
