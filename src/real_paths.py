"""
Single source of truth for real-data (Drosophila) output paths.

Imported by the Snakefile; bash drivers can call it too:
    eval "$(python -m src.real_paths --config <experiment_config.json> --shell)"

Folder names are built from the settings that actually differ between runs,
so they stay short and two different runs never share a folder. Everything a
name does NOT spell out (exact trim coordinates, r-bins, pairing seed, ...) is
recorded in a settings.json inside that folder; check_settings() refuses to
reuse a folder whose settings.json disagrees with the current config.

Layout (one folder per set of flies; e.g. CO/FR, trimmed data, 100 kb windows):
    real_data_analysis/data/drosophila/
        genetic_maps/{chrom}/genetic_map.txt               shared by every fly set
        CO_FR/                                             one data set (see _data_label: original
                                                           DPGP2 VCF + CO_FR popfile = "CO_FR")
            popfile.txt, pseudodiploid_*                   step 1: which flies, how paired
            vcf/{chrom}.trim<s>-<e>.vcf.gz                 step 2: those flies cut from original_vcf
            processed_trimmed/                             step 3: processed data
                settings.json
                {chrom}/polarized.vcf.gz, polarized.diploidGT[.excl-<ids>].vcf.gz, unfolded[.excl-<ids>][.proj<n>x<m>].sfs.pkl
                combined/autosomes.unfolded[.excl-<ids>][.proj<n>x<m>].sfs.pkl
                ld/Chr2R_100kb/                            one LD run
                    settings.json
                    {arm}/windows/, {arm}/LD_stats/, means.varcovs.pkl
        CO_FR_masked_v2/, ZI173_FR_masked_v2/, ...         same three parts, other VCF / popfile
    experiments/{model}/real_trimmed[_<data label>][_excl-<ids>][_proj<n>x<m>]/   fits on that data
        runs/, inferences/                                 combined-autosome SFS fits (+ pooled MomentsLD)
        {chrom}/runs/, {chrom}/inferences/                 per-arm fits
            inferences/moments/, inferences/MomentsLD_100kb/
    With "ld_max_r" set, the MomentsLD fit folders gain _maxr<value>
    (MomentsLD_100kb_maxr3e-05/), as do the per-variant prediction_<variant>/
    and calibration_<variant>/ folders in the rules (see src/ld_paths.py).
(Layout before 2026-12-08: drosophila[_<pop_set>]/, real_vcf[_<pop_set>]/,
drosophila[_<pop_set>]_trimmed/ side by side; backup in
archive/20261208_data_layout_before_reorg/. pop_set replaced by
original_vcf + popfile on 2026-12-10; backup in archive/20261210_data_label_rename/.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from src.ld_paths import maxr_tag

DROSO_BASE_DIR = "real_data_analysis/data/drosophila"
PSEUDODIPLOID_SEED = 42
# Which data a run uses = two paths in the config's real_data_analysis block:
#   original_vcf  the raw VCF ("{chrom}" pattern), e.g. drosophila_data/masked_v2/{chrom}.vcf.gz
#                 (drosophila_data/<short name> is a symlink to the real data folder;
#                 that short name is what ends up in the folder names)
#   popfile       which flies (sample -> population), e.g. config_files/popfiles/ZI173_FR.txt
# The folder names come from those paths (see _data_label), so switching data
# means editing those two lines -- no separate config per data set.
DEFAULT_ORIGINAL_VCF = "drosophila_data/dpgp2_vcf/dpgp2_{chrom}_snps.vcf"
DEFAULT_POPFILE = "config_files/popfiles/CO_FR.txt"


def _data_label(original_vcf: str, popfile: str) -> str:
    """Folder label for a (VCF, popfile) pair: "<popfile name>_<VCF folder>",
    e.g. "ZI173_FR_masked_v2". The original DPGP2 VCF adds no suffix ("ZI173_FR"),
    and the original DPGP2 + CO_FR pair -- the main data set -- gets "" so its
    existing folders (CO_FR/, real_trimmed_proj9x8/) keep their names."""
    vcf_dir = Path(original_vcf).parent.name
    stem = Path(popfile).stem
    if Path(original_vcf).parent == Path(DEFAULT_ORIGINAL_VCF).parent:
        return "" if stem == Path(DEFAULT_POPFILE).stem else stem
    return f"{stem}_{vcf_dir}"


def _bp_label(bp: int) -> str:
    if bp % 1_000_000 == 0:
        return f"{bp // 1_000_000}Mb"
    if bp % 1_000 == 0:
        return f"{bp // 1_000}kb"
    return f"{bp}bp"


def _arms_label(arms) -> str:
    # ["Chr3L"] -> "Chr3L";  ["Chr2L","Chr3L","ChrX"] -> "Chr2L-3L-X"
    short = [a[3:] if a.startswith("Chr") else a for a in arms]
    return "Chr" + "-".join(short)


def real_paths(cfg: Dict[str, Any], model: str, r_bins: str = "") -> Dict[str, Any]:
    rd = cfg.get("real_data_analysis", {})
    trim = {c: [int(v[0]), int(v[1])] for c, v in sorted(rd.get("trim_region", {}).items())}
    arms = list(rd.get("arms", ["Chr3L"]))
    window_bp = int(rd.get("window_size_bp", 10_000_000))
    nw = rd.get("num_windows", 100)
    nw = "auto" if str(nw).lower() == "auto" else int(nw)
    # Haploid samples left out before pairing (e.g. inversion carriers).
    excl = sorted(rd.get("exclude_samples", []))
    excl_tag = ("excl-" + "-".join(excl)) if excl else ""
    # SFS projection (haplotypes per pop), e.g. {"CO": 9, "FR": 8} -> "proj9x8"
    proj = rd.get("sfs_projection") or {}
    proj_tag = ("proj" + "x".join(str(int(n)) for n in proj.values())) if proj else ""

    # Data set = original_vcf + popfile (see _data_label). Each one has its own
    # folder <DROSO_BASE_DIR>/<label>/ holding its pairing files, its VCF (vcf/)
    # and its processed data (processed_<trimmed|untrimmed>/); the label also goes
    # into the fit folder names, so fits on different data never share a folder.
    if "pop_set" in rd:
        raise ValueError("real_data_analysis.pop_set is gone: set real_data_analysis.popfile "
                         "(e.g. config_files/popfiles/ZI173_FR.txt); folder names now come from "
                         "original_vcf + popfile (src/real_paths.py:_data_label)")
    original_vcf = str(rd.get("original_vcf") or DEFAULT_ORIGINAL_VCF)
    popfile = str(rd.get("popfile") or DEFAULT_POPFILE)
    data_label = _data_label(original_vcf, popfile)
    pop_dir = f"{DROSO_BASE_DIR}/{data_label or Path(DEFAULT_POPFILE).stem}"
    pop_label = f"_{data_label}" if data_label else ""

    trim_label = "trimmed" if trim else "untrimmed"
    droso_dir = f"{pop_dir}/processed_{trim_label}"

    # LD-run name: only what varies between runs. num_windows="auto" means
    # non-overlapping tiling, so it adds nothing; a fixed count is spelled out.
    win = _bp_label(window_bp) + ("" if nw == "auto" else f"x{nw}")
    excl_label = f"_{excl_tag}" if excl else ""
    # genetic_map_scale (optional, real_data_analysis block; default 1.0):
    # multiplies the Comeron map, e.g. 0.5 for a sex-averaged map (Comeron
    # rates are per female meiosis). It changes every pair's r, so the LD
    # statistics differ: the LD-run name gets "_map0.5x" and the map files go
    # to genetic_maps_scale0.5/. Unset/1.0 -> paths as before.
    map_scale = float(rd.get("genetic_map_scale", 1.0))
    map_label = "" if map_scale == 1.0 else f"_map{map_scale:g}x"
    tags = excl_label + map_label
    ld_name = f"{_arms_label(arms)}_{win}{tags}"
    # The MomentsLD *fit* folders (not the LD stats, which keep every r bin)
    # carry "_maxr<value>" when the config sets ld_max_r (src/ld_paths.py), so
    # truncated real fits never land on top of full-range ones -- same rule as
    # the simulation side. Unset reproduces the original names exactly.
    mtag = maxr_tag(cfg)
    fit_sfx = f"_{mtag}" if mtag else ""
    ld_engine_arm = f"MomentsLD_{win}{tags}{fit_sfx}"         # per-arm fit subdir
    ld_engine = f"MomentsLD_{ld_name}{fit_sfx}"               # pooled fit subdir

    # Fits depend on which samples went into the SFS/LD, so the exclusion is
    # part of the fit folder name, e.g. real_trimmed_excl-FR217-FR361. Fits
    # with parameters held fixed (config fixed_parameters, numeric values) are a
    # different model, so they get their own folder too, e.g.
    # real_trimmed_excl-FR217-FR361_fix-N_CO0-1 -- never mixed with free fits.
    fixed = {k: v for k, v in sorted((cfg.get("fixed_parameters") or {}).items())
             if isinstance(v, (int, float))}
    fix_label = ("_fix-" + "-".join(f"{k}-{v:g}" for k, v in fixed.items())) if fixed else ""
    proj_label = f"_{proj_tag}" if proj else ""
    # experiments_root (default "experiments"): top folder for the real-data
    # side -- fits, calibration, bootstrap -- e.g. "experiments_neutral" for a
    # second set of trained models kept next to the first.
    exp_root = str(cfg.get("experiments_root") or "experiments").rstrip("/")
    fit_root = f"{exp_root}/{model}/real_{trim_label}{pop_label}{excl_label}{proj_label}{fix_label}"

    # The MomentsLD best fit that everything downstream reads (combine,
    # predictions, calibration). pooling_mode "individual" fits each arm on its
    # own, under <fit_root>/<arm>/inferences/<ld_engine_arm>/; with one arm that
    # is THE fit. Pooled (or several arms): the pooled fit.
    pooling = rd.get("pooling_mode", "pooled")
    if pooling == "individual" and len(arms) == 1:
        ld_fit = f"{fit_root}/{arms[0]}/inferences/{ld_engine_arm}/best_fit.pkl"
    else:
        ld_fit = f"{fit_root}/inferences/{ld_engine}/best_fit.pkl"

    data_settings = {
        "trim_region": trim,
        "pseudodiploid_seed": PSEUDODIPLOID_SEED,
    }
    if data_label:   # only for non-main data, so the main data's settings.json files still match
        data_settings["original_vcf"] = original_vcf
        data_settings["popfile"] = popfile
    ld_settings = {
        **data_settings,
        "exclude_samples": excl,
        "arms": arms,
        "window_size_bp": window_bp,
        "num_windows": nw,
        "r_bins": r_bins,
    }
    if map_scale != 1.0:   # only when set, so existing settings.json files still match
        ld_settings["genetic_map_scale"] = map_scale

    return {
        "DROSO_BASE_DIR": DROSO_BASE_DIR,
        "DATA_LABEL": data_label,
        # sample -> population map the pipeline reads (the config's popfile path)
        "REAL_POPFILE": popfile,
        # popfile flies cut from original_vcf by rule make_real_vcf
        "REAL_VCF_DIR": f"{pop_dir}/vcf",
        "DROSO_DIR": droso_dir,
        "REAL_LD_NAME": ld_name,
        "EXCLUDE_SAMPLES": ",".join(excl),
        # pairing files + diploid-VCF suffix carry the exclusion so runs with
        # different sample sets never share a file
        "PSEUDODIPLOID_PAIRS": f"{pop_dir}/pseudodiploid_pairs.seed{PSEUDODIPLOID_SEED}{'.' + excl_tag if excl else ''}.tsv",
        "PSEUDODIPLOID_POPFILE": f"{pop_dir}/pseudodiploid_popfile.seed{PSEUDODIPLOID_SEED}{'.' + excl_tag if excl else ''}.txt",
        "DIPLOID_SUFFIX": f".{excl_tag}" if excl else "",
        # same tag in the SFS file names (unfolded<suffix>.sfs.pkl), plus the
        # projection, so SFSs from different sample sets/sizes never share a file
        "SFS_SUFFIX": "".join(f".{t}" for t in (excl_tag, proj_tag) if t),
        "REAL_LD_ROOT": f"{droso_dir}/ld/{ld_name}",
        "REAL_LD_ENGINE": ld_engine,
        "REAL_LD_ENGINE_ARM": ld_engine_arm,
        "REAL_LD_FIT": ld_fit,
        "REAL_FIT_ROOT": fit_root,
        "REAL_RUN_ROOT": f"{fit_root}/runs",
        "REAL_INF_ROOT": f"{fit_root}/inferences",
        "REAL_RUN_ROOT_CHROM": f"{fit_root}/{{chrom}}/runs",
        "REAL_INF_ROOT_CHROM": f"{fit_root}/{{chrom}}/inferences",
        "GENMAP_DIR": f"{DROSO_BASE_DIR}/genetic_maps" + ("" if map_scale == 1.0 else f"_scale{map_scale:g}"),
        "GENMAP_SCALE": map_scale,
        "_settings": {droso_dir: data_settings, f"{droso_dir}/ld/{ld_name}": ld_settings},
    }


def check_settings(settings_by_dir: Dict[str, Dict[str, Any]]) -> None:
    """Raise if an existing folder's settings.json disagrees with the config."""
    for d, want in settings_by_dir.items():
        f = Path(d) / "settings.json"
        if not f.exists():
            continue
        have = json.loads(f.read_text())
        if have != json.loads(json.dumps(want)):
            diff = {k: (have.get(k), want.get(k)) for k in set(have) | set(want) if have.get(k) != want.get(k)}
            raise ValueError(
                f"{d} was made with different settings than the current config "
                f"(setting: (on disk, config)) {diff}. Archive or rename that folder, "
                f"or change the config back."
            )


def write_settings(settings_by_dir: Dict[str, Dict[str, Any]]) -> None:
    """Write settings.json into each folder that exists and doesn't have one yet."""
    for d, want in settings_by_dir.items():
        f = Path(d) / "settings.json"
        if Path(d).is_dir() and not f.exists():
            f.write_text(json.dumps(want, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Print real-data paths for a config.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--shell", action="store_true", help="print KEY=\"value\" lines for bash eval")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    p = real_paths(cfg, cfg["demographic_model"])
    for k, v in p.items():
        if k.startswith("_"):
            continue
        print(f'{k}="{v}"' if args.shell else f"{k}: {v}")


if __name__ == "__main__":
    main()
