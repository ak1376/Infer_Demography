#!/usr/bin/env python3
"""
The real data's LD windows, for cutting calibration replicates the same way
(read by calibration_ld_replicate.py).

Same bounds as checkpoint real_vcf_windows / split_vcf_windows.py: windows of
window_size_bp spread evenly from the first to the last SNP of the arm's
phased VCF. Simulated positions are real positions minus the region start of
the config's recombination map, so the region start is recorded too.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _positions(vcf: Path) -> tuple[int, int]:
    out = subprocess.run(["bcftools", "query", "-f", "%POS\n", str(vcf)],
                         check=True, capture_output=True, text=True).stdout.split()
    if not out:
        raise SystemExit(f"no sites in {vcf}")
    return int(out[0]), int(out[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--real-vcf", required=True, type=Path, help="the arm's phased VCF")
    ap.add_argument("--r-bins", required=True, help="comma-separated r-bin edges of the real LD")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    from src.windowing import compute_window_bounds

    cfg = json.loads(a.config.read_text())
    region = (cfg.get("recombination") or {}).get("region")
    if not region:
        raise SystemExit("config has no recombination.region (needed to line simulated "
                         "windows up with the real ones)")
    rd = cfg.get("real_data_analysis", {})
    wbp = int(rd.get("window_size_bp", 10_000_000))
    first, last = _positions(a.real_vcf)
    nw = rd.get("num_windows", 100)
    n = max((last - first + 1) // wbp, 1) if str(nw).lower() == "auto" else int(nw)
    out = {"real_vcf": str(a.real_vcf), "first": first, "last": last, "window_size": wbp,
           "region_start": int(region[0]), "r_bins": a.r_bins,
           "bounds": compute_window_bounds(first, last, wbp, n)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print(f"{len(out['bounds'])} windows x {wbp} bp ({first}-{last}), region start {region[0]} -> {a.out}")


if __name__ == "__main__":
    main()
