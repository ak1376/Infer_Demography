"""
Where a simulation's MomentsLD outputs live, given the experiment config.

Pruning (optional, one level at a time) thins each LD window before LD stats
are computed. Everything derived from the thinned windows -- LD stats,
means/varcovs, optimizer fits -- goes under MomentsLD/pruning/<tag>/ so pruned
and unpruned results never mix:

    prune_mode   prune_keep_values   tag       MomentsLD subdir
    off / null   -                   None      MomentsLD
    "fraction"   [0.15]              thin15    MomentsLD/pruning/thin15
    "count"      [5000]              n5000     MomentsLD/pruning/n5000

fraction keeps that share of sites; count keeps min(n_sites, N) (see
src/prune_vcf.py). Shared by rules/simulation_rules.smk and
src/feature_extraction_helpers.py.
"""
from __future__ import annotations


def prune_setting(cfg: dict) -> tuple[str, float] | None:
    """(mode, value) when pruning is on, else None."""
    mode = cfg.get("prune_mode") or "off"
    if mode == "off":
        return None
    if mode not in ("fraction", "count"):
        raise ValueError(f'prune_mode must be "off", "fraction" or "count", got {mode!r}')
    values = cfg.get("prune_keep_values") or []
    if len(values) != 1:
        raise ValueError(
            f"prune_keep_values must hold exactly one value when pruning is on, got {values!r}"
        )
    return mode, float(values[0])


def prune_tag(cfg: dict) -> str | None:
    """Folder tag for the active pruning setting (thinNN / nNNNN), or None."""
    setting = prune_setting(cfg)
    if setting is None:
        return None
    mode, value = setting
    return f"thin{round(value * 100):02d}" if mode == "fraction" else f"n{int(value)}"


def prune_flag(cfg: dict) -> str:
    """src/prune_vcf.py argument for the active pruning setting ("" if off)."""
    setting = prune_setting(cfg)
    if setting is None:
        return ""
    mode, value = setting
    return f"--keep-fractions {value}" if mode == "fraction" else f"--keep-counts {int(value)}"


def momentsld_subdir(cfg: dict) -> str:
    """MomentsLD or MomentsLD/pruning/<tag>, relative to a sim's inference dir."""
    tag = prune_tag(cfg)
    return f"MomentsLD/pruning/{tag}" if tag else "MomentsLD"


# ---------------------------------------------------------------------------
# Truncated r bins (experiment config "ld_max_r")
#
# With ld_max_r set, the MomentsLD fit uses only the r bins whose upper edge
# is <= ld_max_r (the LD stats / means.varcovs keep every bin). Everything
# derived from that fit gets a "maxr<value>" tag, so full-range and truncated
# results never overwrite each other:
#
#     output                      ld_max_r unset          ld_max_r = 3e-5
#     MomentsLD fit (per restart  <ld subdir>/            <ld subdir>/maxr3e-05/
#       and aggregated)
#     combined per-sim results    all_inferences.pkl      all_inferences_maxr3e-05.pkl
#     modeling folders            modeling_<variant>      modeling_<variant>_maxr3e-05
#
# Unset reproduces the original paths exactly.
# ---------------------------------------------------------------------------
def ld_max_r(cfg: dict) -> float | None:
    """The configured r cutoff, or None for the full r range."""
    value = cfg.get("ld_max_r")
    return None if value is None else float(value)


def maxr_tag(cfg: dict) -> str | None:
    """Folder/file tag for the r cutoff (e.g. "maxr3e-05"), or None."""
    value = ld_max_r(cfg)
    return None if value is None else f"maxr{value:g}"


def momentsld_fit_subdir(cfg: dict) -> str:
    """Where MomentsLD fits go, relative to a sim's inference/run dir:
    momentsld_subdir(cfg), plus /maxr<value> when ld_max_r is set."""
    tag = maxr_tag(cfg)
    base = momentsld_subdir(cfg)
    return f"{base}/{tag}" if tag else base


def all_inferences_name(cfg: dict) -> str:
    """File name of the combined per-sim results."""
    tag = maxr_tag(cfg)
    return f"all_inferences_{tag}.pkl" if tag else "all_inferences.pkl"


def modeling_suffix(cfg: dict) -> str:
    """Suffix appended to modeling_<variant> folder names ("" when unset)."""
    tag = maxr_tag(cfg)
    return f"_{tag}" if tag else ""


if __name__ == "__main__":
    # For bash scripts:  python3 src/ld_paths.py <experiment config> <name>
    # where <name> is one of the functions above (momentsld_subdir,
    # momentsld_fit_subdir, all_inferences_name, modeling_suffix, ...).
    import json
    import sys

    cfg_path, name = sys.argv[1], sys.argv[2]
    allowed = {"momentsld_subdir", "momentsld_fit_subdir", "all_inferences_name",
               "modeling_suffix", "maxr_tag", "prune_tag"}
    if name not in allowed:
        sys.exit(f"ld_paths.py: unknown name {name!r}; choose from {sorted(allowed)}")
    with open(cfg_path) as fh:
        out = globals()[name](json.load(fh))
    print("" if out is None else out)
