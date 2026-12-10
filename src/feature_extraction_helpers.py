#!/usr/bin/env python3
# src/feature_extraction_helpers.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import pickle
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ld_paths import momentsld_subdir, all_inferences_name

# =============================================================================
# Constants
# =============================================================================

TOOLS_DEFAULT: Tuple[str, ...] = ("dadi", "moments", "momentsLD")

# New covariate feature/target column name
BGS_COVERAGE_COL: str = "bgs_target_coverage_frac"


# =============================================================================
# IO utilities
# =============================================================================


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def dump_json(obj: Any, path: Path, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=indent))


def dump_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(obj))


def load_pickle(path: Path) -> Any:
    return pickle.loads(path.read_bytes())


# =============================================================================
# BGS coverage reader
# =============================================================================


def read_bgs_target_coverage_frac(sim_dir: Path) -> float:
    """
    Read target_coverage_frac from <sim_dir>/bgs.meta.json.

    - If bgs.meta.json is missing, malformed, or target_coverage_frac is null/missing:
      returns 0.0 (neutral or no-BGS).
    - Otherwise returns float(target_coverage_frac).
    """
    meta_path = sim_dir / "bgs.meta.json"
    if not meta_path.exists():
        return 0.0
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return 0.0

    v = meta.get("target_coverage_frac", None)
    if v is None:
        return 0.0
    try:
        return float(v)
    except Exception:
        return 0.0


# =============================================================================
# Stats / normalization helpers
# =============================================================================


def prior_stats(
    priors: Dict[str, List[float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Priors are sampled log-uniformly (see src.simulation.sample_params:
    10 ** rng.uniform(log10(lo), log10(hi))), so mu/sigma are computed in
    log10-space to match: mu=(log10 lo + log10 hi)/2, sigma=(log10 hi -
    log10 lo)/sqrt(12). normalise_df applies these to log10(value), not the
    raw value -- linear normalization of a log-uniformly-sampled parameter
    would compress most of its range into a narrow sliver near one end (e.g.
    the entire bottom decade of a 3-decade prior lands within ~0.03 z-units
    of the boundary), destroying resolution for exactly the values that
    occur just as often as any other order of magnitude.
    """
    mu: Dict[str, float] = {}
    sigma: Dict[str, float] = {}
    for p, (lo, hi) in priors.items():
        lo = float(lo)
        hi = float(hi)
        if lo <= 0 or hi <= 0:
            raise ValueError(
                f"Prior bounds for '{p}' must be positive for log-uniform "
                f"normalization; got [{lo}, {hi}]. (This mirrors "
                f"src.simulation.sample_params's own requirement, since "
                f"these parameters are sampled log-uniformly.)"
            )
        log_lo = np.log10(lo)
        log_hi = np.log10(hi)
        mu[p] = (log_lo + log_hi) / 2.0
        sigma[p] = (log_hi - log_lo) / np.sqrt(12.0)
    return mu, sigma


def coverage_stats(
    cfg: Dict,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    LINEAR z-score stats for BGS_COVERAGE_COL, keyed by that exact column name.

    Unlike the demographic priors, coverage is sampled linearly-uniformly
    (src.simulation.sample_coverage_percent: rng.uniform(lo, hi) on
    selection.coverage_percent, in percent) and stored as a fraction, so
    mu=(lo+hi)/200 and sigma=(hi-lo)/(100*sqrt(12)), applied to the raw
    fraction (no log10). Pass the result to normalise_df's emp_mu/emp_sigma
    (its linear, exact-column-name path); invert with value*sigma + mu.

    Only engine='slim' samples coverage. For msprime the column is a constant
    0.0 (see read_bgs_target_coverage_frac), so this returns empty dicts and
    the column is left as-is.
    """
    if cfg.get("engine") != "slim":
        return {}, {}
    bounds = (cfg.get("selection") or {}).get("coverage_percent")
    if bounds is None:
        return {}, {}
    lo, hi = float(bounds[0]) / 100.0, float(bounds[1]) / 100.0
    if hi <= lo:
        raise ValueError(
            f"selection.coverage_percent must have low < high; got {bounds}."
        )
    return (
        {BGS_COVERAGE_COL: (lo + hi) / 2.0},
        {BGS_COVERAGE_COL: (hi - lo) / np.sqrt(12.0)},
    )


def base_param(col: str) -> str:
    """
    Strip tool prefix and optional _rep_ suffix to obtain the base parameter name.

    Note: columns that are not tool-param columns (e.g. FIM_element_*, SFSres_*, BGS_COVERAGE_COL)
    will just pass through unchanged except for _rep_ stripping behavior if present.
    """
    name = col
    for pref in ("moments_", "dadi_", "momentsLD_"):
        if name.startswith(pref):
            name = name[len(pref) :]
            break
    name = name.split("_rep_", 1)[0]
    return name


def normalise_df(
    df: pd.DataFrame,
    mu: Dict[str, float],
    sigma: Dict[str, float],
    *,
    emp_mu: Dict[str, float] | None = None,
    emp_sigma: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Z-score normalize columns whose base_param exists in mu/sigma (uniform-prior
    stats, for parameter columns like dadi_N_ANC_rep_0).

    emp_mu/emp_sigma (optional) additionally z-score SFSres_*/FIM_element_*
    columns keyed by their exact column name (not base_param, since these
    aren't tool/param/rep columns) using empirical mean/std -- typically
    computed once from the training split by empirical_stats_for_prefixes()
    and reused for tune/val/real-data rows so all of them share one scale.

    BGS coverage is linearly-uniformly sampled, so do NOT add it to priors
    (that path z-scores log10(value)). Normalize it linearly instead by
    passing coverage_stats(cfg) as emp_mu/emp_sigma.
    """
    out = df.copy()
    for col in out.columns:
        k = base_param(col)
        if k in mu:
            out[col] = (np.log10(out[col]) - mu[k]) / sigma[k]
        elif emp_mu is not None and col in emp_mu:
            out[col] = (out[col] - emp_mu[col]) / emp_sigma[col]
    return out


def empirical_stats_for_prefixes(
    df: pd.DataFrame,
    prefixes: tuple[str, ...] = ("SFSres_", "FIM_element_", "sfs_", "ld_"),
) -> tuple[Dict[str, float], Dict[str, float]]:
    """
    Per-column empirical mean/std for columns starting with any of `prefixes`
    (SFSres_*/FIM_element_*, and the raw-variant sfs_*/ld_* columns -- none
    is a tool/param/rep column, so
    normalise_df's prior-based path never touches them otherwise). Compute
    this from the training split only, then reuse the same stats for
    tune/val/real-data rows so everything shares one scale.
    """
    emp_mu: Dict[str, float] = {}
    emp_sigma: Dict[str, float] = {}
    for col in df.columns:
        if not col.startswith(prefixes):
            continue
        vals = df[col].to_numpy(dtype=float)
        m = float(np.mean(vals))
        s = float(np.std(vals))
        emp_mu[col] = m
        emp_sigma[col] = s if s > 0 else 1.0
    return emp_mu, emp_sigma


# =============================================================================
# Inference extraction helpers
# =============================================================================


def param_dicts(blob: dict) -> List[Dict[str, float]]:
    """
    Return a list of {param: value} dicts (1 per replicate) from all_inferences.pkl.
    Handles both a multi-restart list (dadi/moments/momentsLD top-K) and a
    single-shot dict (e.g. pruning-mode momentsLD).
    """
    if not isinstance(blob, dict) or not blob:
        return []

    bp = blob.get("best_params")
    if isinstance(bp, list):
        return [d for d in bp if isinstance(d, dict)]
    if isinstance(bp, dict):
        return [bp]
    return []


def infer_common_params(
    features_df: pd.DataFrame, targets_df: pd.DataFrame, tools: Sequence[str]
) -> List[str]:
    """Parameters present for all tools AND in targets."""
    common: set[str] = set(targets_df.columns)
    for tool in tools:
        has = {
            c.split("_", 1)[1].split("_rep_", 1)[0]
            for c in features_df.columns
            if c.startswith(f"{tool}_")
        }
        common &= has
    return sorted(common)


def _tool_param_columns(features_df: pd.DataFrame, tool: str, param: str) -> List[str]:
    """All columns for a given tool/param (supports replicate suffix)."""
    pat = re.compile(rf"^{re.escape(tool)}_{re.escape(param)}(?:_rep_\d+)?$")
    return [c for c in features_df.columns if pat.match(c)]


def per_sim_mse_array(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    idx: np.ndarray,
    *,
    tool: str,
    param: str,
    mu: Dict[str, float],
    sigma: Dict[str, float],
    normalized: bool = True,
) -> np.ndarray:
    """
    Per-simulation MSE for one tool/param:
      1) average all replicate columns for this tool/param
      2) squared error vs truth, computed in the same log10-then-z-score
         space normalise_df uses (mu/sigma from prior_stats, which are in
         log10-space since priors are sampled log-uniformly -- see
         prior_stats's docstring). This makes the resulting MSE directly
         comparable to the ML models' validation MSE, which is computed on
         normalise_df's output. Raw-unit MSE (normalized=False) skips the
         transform entirely.
    """
    cols = _tool_param_columns(features_df, tool, param)
    if not cols or param not in targets_df.columns:
        return np.array([], dtype=float)

    out_vals: List[float] = []
    for sid in idx:
        if sid not in features_df.index or sid not in targets_df.index:
            continue

        vals: List[float] = []
        for col in cols:
            v = features_df.at[sid, col]
            if pd.notna(v):
                vals.append(float(v))
        if not vals:
            continue

        pred = float(np.mean(vals))
        tru = float(targets_df.at[sid, param])

        if normalized:
            m = mu.get(param)
            s = sigma.get(param, 0.0)
            if m is None or s <= 0 or pred <= 0 or tru <= 0:
                continue
            pred_n = (np.log10(pred) - m) / s
            tru_n = (np.log10(tru) - m) / s
            se = (pred_n - tru_n) ** 2
        else:
            se = (pred - tru) ** 2

        out_vals.append(se)

    return np.asarray(out_vals, dtype=float)


# =============================================================================
# Residual-engine selector
# =============================================================================


def norm_resid_engines(val: Any) -> List[str]:
    """Normalize residual engine selector from config."""
    if isinstance(val, str):
        v = val.lower()
        return ["moments", "dadi"] if v in ("both", "all") else [v]
    if isinstance(val, (list, tuple, set)):
        keep = [str(e).lower() for e in val if str(e).lower() in {"moments", "dadi"}]
        return keep or ["moments"]
    return ["moments"]


# =============================================================================
# Plotting helpers
# =============================================================================


def plot_mse_bars_with_sem(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    idx: np.ndarray,
    *,
    tools: Sequence[str],
    params: Sequence[str],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    normalized: bool,
    out_path: Path,
    title: str,
) -> None:
    means = {p: [] for p in params}
    sems = {p: [] for p in params}

    for p in params:
        for tool in tools:
            arr = per_sim_mse_array(
                features_df,
                targets_df,
                idx,
                tool=tool,
                param=p,
                mu=mu,
                sigma=sigma,
                normalized=normalized,
            )
            if arr.size:
                means[p].append(float(arr.mean()))
                sems[p].append(float(arr.std(ddof=1) / np.sqrt(len(arr))))
            else:
                means[p].append(np.nan)
                sems[p].append(np.nan)

    n_params = len(list(params))
    n_tools = len(list(tools))
    x = np.arange(n_params)
    width = 0.8 / max(1, n_tools)

    fig, ax = plt.subplots(figsize=(1.8 + 1.8 * n_params, 3.6))
    for i, tool in enumerate(tools):
        ax.bar(
            x + i * width - (n_tools - 1) * width / 2,
            [means[p][i] for p in params],
            width=width,
            yerr=[sems[p][i] for p in params],
            capsize=3,
            label=tool,
        )

    ax.set_xticks(x, list(params), rotation=30, ha="right")
    ax.set_ylabel("Normalized MSE" if normalized else "MSE")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_estimates_vs_truth_grid_multi_rep(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    tools: Sequence[str] = TOOLS_DEFAULT,
    params: Optional[Sequence[str]] = None,
    figsize_per_panel: Tuple[float, float] = (3.2, 3.0),
    out_path: Path = Path("features_scatterplot.png"),
    colorize_reps_tools: Sequence[str] = ("momentsLD",),
) -> None:
    """Scatter panels: true vs estimated per tool × parameter."""
    if params is None:
        common: set[str] = set(targets_df.columns)
        for tool in tools:
            has = {
                c.split("_", 1)[1].split("_rep_", 1)[0]
                for c in features_df.columns
                if c.startswith(f"{tool}_")
            }
            common &= has
        if not common:
            raise ValueError("No common parameters across selected tools & targets.")
        params = sorted(common)

    tools = list(tools)
    params = list(params)
    colorize_reps_tools = set(colorize_reps_tools)

    palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", []) or [
        "C0",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
    ]
    tool_color = {tool: palette[i % len(palette)] for i, tool in enumerate(tools)}

    n_rows, n_cols = len(tools), len(params)
    fig = plt.figure(
        figsize=(figsize_per_panel[0] * n_cols, figsize_per_panel[1] * n_rows)
    )

    for r, tool in enumerate(tools):
        for c, p in enumerate(params):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c + 1)

            pattern = re.compile(rf"^{re.escape(tool)}_{re.escape(p)}(?:_rep_(\d+))?$")
            matches: List[Tuple[Optional[int], str]] = []
            for col in features_df.columns:
                m = pattern.match(col)
                if m:
                    rep = int(m.group(1)) if m.group(1) is not None else None
                    matches.append((rep, col))
            matches.sort(key=lambda t: (-1 if t[0] is None else t[0]))

            y = targets_df[p]

            x_all = [features_df[col].to_numpy() for _, col in matches]
            if x_all:
                x_all = np.concatenate(x_all)
                xmin, xmax = np.nanmin(x_all), np.nanmax(x_all)
                ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
                lo = min(xmin, ymin)
                hi = max(xmax, ymax)
            else:
                lo, hi = float(y.min()), float(y.max())

            made_tool_label = False
            for rep, col in matches:
                x = features_df[col]
                if tool in colorize_reps_tools:
                    lbl = f"rep_{rep}" if rep is not None else tool
                    ax.scatter(x, y, s=16, alpha=0.75, label=lbl)
                else:
                    lbl = tool if not made_tool_label else None
                    ax.scatter(
                        x, y, s=16, alpha=0.75, label=lbl, color=tool_color[tool]
                    )
                    if lbl is not None:
                        made_tool_label = True

            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")

            if r == 0:
                ax.set_title(p)
            if c == 0:
                ax.set_ylabel(f"{tool}\nTrue")
            if r == n_rows - 1:
                ax.set_xlabel("Estimated")

            if len(matches) > 0:
                ax.legend(fontsize=7, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# =============================================================================
# Metrics
# =============================================================================


def compute_split_metrics_for_tool(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    tool: str,
    params: Sequence[str],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    normalized: bool = True,
) -> Dict[str, Any]:
    def _split_mse(idx: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for p in params:
            errs = per_sim_mse_array(
                features_df,
                targets_df,
                idx,
                tool=tool,
                param=p,
                mu=mu,
                sigma=sigma,
                normalized=normalized,
            )
            if errs.size:
                out[p] = float(np.mean(errs))
        return out

    train_mse = _split_mse(train_idx)
    val_mse = _split_mse(val_idx)

    def _overall(d: Dict[str, float]) -> float:
        arr = np.array(list(d.values()), dtype=float)
        return float(np.mean(arr)) if arr.size else float("nan")

    return {
        "training": _overall(train_mse),
        "validation": _overall(val_mse),
        "training_mse": train_mse,
        "validation_mse": val_mse,
    }


# =============================================================================
# Outlier filtering
# =============================================================================


@dataclass(frozen=True)
class OutlierFilterConfig:
    tol_rel: float = 1e-9
    tol_abs: float = 0.0
    zmax: float = 6.0
    preview_rows: int = -1  # -1 => all


def filter_extreme_outliers(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    priors: Dict[str, List[float]],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    cfg: OutlierFilterConfig,
    *,
    save_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Drop a row if ANY demographic column is:
      - NaN/inf OR
      - outside prior bounds (with tol) AND |z|>zmax

    Note: This only considers columns whose base_param(col) is present in priors.
    So BGS_COVERAGE_COL is ignored (it is a target, not a demographic param).
    """

    def _parse_tool_rep(col: str) -> Tuple[str, Optional[int]]:
        tool = col.split("_", 1)[0]
        m = re.search(r"_rep_(\d+)$", col)
        return tool, (int(m.group(1)) if m else None)

    keep = pd.Series(True, index=features_df.index)
    outlier_records: List[Dict[str, Any]] = []

    for col in features_df.columns:
        k = base_param(col)
        if k not in priors:
            continue

        lo, hi = map(float, priors[k])
        mu_k, sg_k = float(mu[k]), float(sigma[k])
        s = features_df[col].astype(float)

        finite = np.isfinite(s.to_numpy())
        scale = max(1.0, abs(lo), abs(hi))
        eps = max(cfg.tol_abs, cfg.tol_rel * scale)

        outside_lo = s < (lo - eps)
        outside_hi = s > (hi + eps)

        # z-scored in log10-space to match prior_stats/normalise_df (these
        # params are sampled log-uniformly). A non-positive s can't be
        # log10'd -- treat that as maximally extreme (big_z=True) rather
        # than silently NaN-ing out of the check (it's already outside a
        # strictly-positive prior's bounds anyway).
        log_s = np.log10(s.where(s > 0))
        z = (log_s - mu_k) / sg_k
        big_z = (~np.isfinite(z)) | (z.abs() > cfg.zmax)

        extreme = (outside_lo | outside_hi) & big_z
        bad = (~finite) | extreme

        if bad.any():
            tool, rep = _parse_tool_rep(col)
            for sid_i, val, fin, is_lo, is_hi, is_bigz in zip(
                s.index,
                s.to_numpy(),
                finite,
                outside_lo.to_numpy(),
                outside_hi.to_numpy(),
                big_z.to_numpy(),
            ):
                if not fin:
                    reason = "nan_or_inf"
                elif (is_lo or is_hi) and is_bigz:
                    reason = "extreme_below_lo" if is_lo else "extreme_above_hi"
                else:
                    continue

                outlier_records.append(
                    {
                        "sid": sid_i,
                        "column": col,
                        "tool": tool,
                        "rep": rep,
                        "base_param": k,
                        "value": float(val) if np.isfinite(val) else np.nan,
                        "lo": lo,
                        "hi": hi,
                        "mu": mu_k,
                        "sigma": sg_k,
                        "z": float(
                            ((val - mu_k) / sg_k) if np.isfinite(val) else np.nan
                        ),
                        "eps": eps,
                        "reason": reason,
                    }
                )

        keep &= ~bad

    outliers_df = (
        pd.DataFrame(outlier_records).sort_values(["sid", "column"])
        if outlier_records
        else pd.DataFrame()
    )

    # optional write
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        preview_path = save_dir / "outliers_preview.txt"
        outliers_path = save_dir / "outliers_removed.tsv"

        kept_count = int(keep.sum())
        dropped_count = int((~keep).sum())
        total_rows = len(keep)

        if not outliers_df.empty:
            outliers_df.to_csv(outliers_path, sep="\t", index=False)

            show_all = (cfg.preview_rows is None) or (int(cfg.preview_rows) < 0)
            to_show = (
                len(outliers_df)
                if show_all
                else min(int(cfg.preview_rows), len(outliers_df))
            )

            with open(preview_path, "w") as fh:
                fh.write("Outlier filtering summary\n")
                fh.write("=========================\n")
                fh.write(
                    f"kept {kept_count} / {total_rows} rows ({dropped_count} dropped)\n"
                )
                fh.write(
                    f"zmax={cfg.zmax}, tol_rel={cfg.tol_rel}, tol_abs={cfg.tol_abs}\n"
                )
                fh.write(f"total outlier rows: {len(outliers_df)}\n\n")
                fh.write(
                    "All outlier rows:\n" if show_all else f"First {to_show} rows:\n"
                )
                fh.write(
                    (outliers_df if show_all else outliers_df.head(to_show)).to_string(
                        index=False
                    )
                )
                fh.write("\n\nCounts by base_param and reason:\n")
                counts = (
                    outliers_df.groupby(["base_param", "reason"])
                    .size()
                    .reset_index(name="n")
                    .sort_values(["base_param", "reason"])
                )
                fh.write(counts.to_string(index=False))
                fh.write("\n")
        else:
            # Write an empty TSV with headers so Snakemake outputs are consistent.
            outliers_df.to_csv(outliers_path, sep="\t", index=False)
            with open(preview_path, "w") as fh:
                fh.write("Outlier filtering summary\n")
                fh.write("=========================\n")
                fh.write(
                    f"kept {kept_count} / {total_rows} rows ({dropped_count} dropped)\n"
                )
                fh.write(
                    f"zmax={cfg.zmax}, tol_rel={cfg.tol_rel}, tol_abs={cfg.tol_abs}\n"
                )
                fh.write("No extreme outliers detected.\n")

    return (
        features_df.loc[keep].copy(),
        targets_df.loc[keep].copy(),
        keep,
        outliers_df,
    )


# =============================================================================
# Dataset building: load → assemble features/targets
# =============================================================================


@dataclass(frozen=True)
class DatasetBuildConfig:
    model: str
    n_sims: int
    use_fim_features: bool
    use_residuals: bool
    residual_engines: List[str]
    priors: Dict[str, List[float]]
    seed: int = 42
    train_pct: float = 0.8
    tune_pct: float = 0.1
    # "inference" | "raw_sfs" | "raw_sfs_ld" -- see raw_feature_row()
    feature_source: str = "inference"
    # MomentsLD output dir under inferences/sim_<sid>/ (src/ld_paths.py)
    ld_subdir: str = "MomentsLD"
    # combined per-sim results file: all_inferences.pkl, or
    # all_inferences_maxr<value>.pkl with ld_max_r set (src/ld_paths.py)
    inferences_name: str = "all_inferences.pkl"


def _sfs_interior(sfs) -> np.ndarray:
    """Flattened SFS without the fixed/monomorphic edge entries on any axis."""
    arr = np.asarray(sfs, dtype=float)  # masked entries -> 0
    return arr[tuple(slice(1, -1) for _ in range(arr.ndim))].flatten()


# MomentsLD means are normalized by population 0 (moments.LD's default
# normalization=0), so these two stats are identically 1 -- no information.
_LD_NORMALIZATION_STATS = {"pi2_0_0_0_0", "H_0_0"}


def _ld_means_named(mv: dict) -> Dict[str, float]:
    """
    MomentsLD means as {name: value}: ld_b<bin>_<stat> for each r-bin's LD
    stats, then ld_<stat> for the final heterozygosity block. Drops the
    normalization stats (constant 1).
    """
    ld_stats, h_stats = mv["stats"]
    *bin_means, h_means = mv["means"]
    out: Dict[str, float] = {}
    for b, means in enumerate(bin_means):
        for stat, v in zip(ld_stats, means):
            if stat not in _LD_NORMALIZATION_STATS:
                out[f"ld_b{b:02d}_{stat}"] = float(v)
    for stat, v in zip(h_stats, h_means):
        if stat not in _LD_NORMALIZATION_STATS:
            out[f"ld_{stat}"] = float(v)
    return out


def raw_feature_row(
    sim_dir: Path, ld_dir: Path, *, with_ld: bool
) -> Dict[str, float] | None:
    """
    Baseline (no-inference) features for one simulation: the observed SFS
    interior as sfs_<i>, plus (with_ld) the MomentsLD means (see
    _ld_means_named). None if an input is missing or non-finite.
    """
    sfs_path = sim_dir / "SFS.pkl"
    mv_path = ld_dir / "means.varcovs.pkl"
    if not sfs_path.exists() or (with_ld and not mv_path.exists()):
        return None

    # zero-padded so build_feature_target_tables' column sort keeps numeric order
    sfs = _sfs_interior(load_pickle(sfs_path))
    row = {f"sfs_{i:04d}": float(v) for i, v in enumerate(sfs)}
    if with_ld:
        row.update(_ld_means_named(load_pickle(mv_path)))

    if not np.all(np.isfinite(list(row.values()))):
        return None
    return row


def build_feature_target_tables(
    cfg: DatasetBuildConfig,
    *,
    sim_basedir: Path,
    infer_basedir: Path,
    exclude_sims: set | None = None,
    only_sims: set | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: List[Dict[str, float]] = []
    target_rows: List[Dict[str, float]] = []
    index: List[int] = []

    for sid in range(cfg.n_sims):
        if only_sims is not None and sid not in only_sims:
            continue
        if exclude_sims is not None and sid in exclude_sims:
            continue
        inf_pickle = infer_basedir / f"sim_{sid}" / cfg.inferences_name
        truth_pickle = sim_basedir / f"{sid}/sampled_params.pkl"
        if not truth_pickle.exists():
            continue

        truth_raw = pickle.load(truth_pickle.open("rb"))
        truth = dict(truth_raw)  # don't mutate original object

        sim_dir = sim_basedir / f"{sid}"
        cov = read_bgs_target_coverage_frac(sim_dir)

        # ---- BGS coverage (feature + target)
        truth[BGS_COVERAGE_COL] = float(cov)

        # ---- raw-feature baseline: no inference results involved
        if cfg.feature_source != "inference":
            raw_row = raw_feature_row(
                sim_dir,
                infer_basedir / f"sim_{sid}" / cfg.ld_subdir,
                with_ld=cfg.feature_source == "raw_sfs_ld",
            )
            if raw_row is None:
                continue
            feature_rows.append(raw_row)
            target_rows.append(truth)
            index.append(sid)
            continue

        data = pickle.load(inf_pickle.open("rb")) if inf_pickle.exists() else {}
        row: Dict[str, float] = {}

        # ---- inferred params
        for tool in TOOLS_DEFAULT:
            if tool in data and data[tool] is not None:
                for rep_idx, pdict in enumerate(param_dicts(data[tool])):
                    if not isinstance(pdict, dict):
                        continue
                    for k, v in pdict.items():
                        if v is None or (isinstance(v, float) and np.isnan(v)):
                            continue
                        row[f"{tool}_{k}_rep_{rep_idx}"] = float(v)

        # ---- FIM
        if cfg.use_fim_features and isinstance(data.get("FIM"), dict) and data["FIM"]:
            engines = list(data["FIM"].keys())
            eng_pick = "moments" if "moments" in engines else engines[0]
            tri = data["FIM"].get(eng_pick, {}).get("tri_flat", None)
            if tri is not None:
                for k, v in enumerate(tri):
                    row[f"FIM_element_{k}"] = float(v)

        # ---- SFS residuals
        if cfg.use_residuals and isinstance(data.get("SFS_residuals"), dict):
            res_block = data["SFS_residuals"]
            for eng in cfg.residual_engines:
                payload = res_block.get(eng)
                if not isinstance(payload, dict):
                    continue
                # combine_results stores the flat residual vector under "vector"
                # (fall back to "flat" for any legacy pickles).
                flat = payload.get("vector", payload.get("flat"))
                if flat is None:
                    continue
                for k, v in enumerate(flat):
                    row[f"SFSres_{eng}_{k}"] = float(v)

        feature_rows.append(row)
        target_rows.append(truth)
        index.append(sid)

    feat_df = pd.DataFrame(feature_rows, index=index).sort_index(axis=1)
    targ_df = pd.DataFrame(target_rows, index=index).sort_index(axis=1)
    return feat_df, targ_df


def split_indices(
    index: np.ndarray,
    *,
    seed: int,
    train_pct: float,
    tune_pct: float,
) -> Dict[str, np.ndarray]:
    """
    Assign each sim to train/tune/val from a seeded draw keyed by its own sim
    id, so a sim lands in the same split in every modeling variant no matter
    which other sims were filtered out. Split sizes are therefore
    approximately (not exactly) train_pct / tune_pct / rest.
    """
    if train_pct + tune_pct >= 1.0:
        raise ValueError("train_pct + tune_pct must be < 1.0")

    u = np.array(
        [np.random.default_rng([int(seed), int(sid)]).random() for sid in index]
    )
    return {
        "train_idx": index[u < train_pct],
        "tune_idx": index[(u >= train_pct) & (u < train_pct + tune_pct)],
        "val_idx": index[u >= train_pct + tune_pct],
    }


def write_dataset_pickles(
    *,
    datasets_dir: Path,
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    features_norm_df: pd.DataFrame,
    targets_norm_df: pd.DataFrame,
    split: Dict[str, np.ndarray],
) -> None:
    datasets_dir.mkdir(parents=True, exist_ok=True)

    dump_pickle(features_df, datasets_dir / "features_df.pkl")
    dump_pickle(targets_df, datasets_dir / "targets_df.pkl")

    split_indices_json = {
        "train_idx": split["train_idx"].tolist(),
        "tune_idx": split["tune_idx"].tolist(),
        "val_idx": split["val_idx"].tolist(),
    }
    dump_json(split_indices_json, datasets_dir / "split_indices.json", indent=2)

    # normalized splits (the un-normalized ones are just features_df/targets_df
    # indexed by split_indices.json, so they aren't written separately)
    for name, idx in split.items():
        dump_pickle(
            features_norm_df.loc[idx],
            datasets_dir / f"normalized_{name.replace('_idx','')}_features.pkl",
        )
        dump_pickle(
            targets_norm_df.loc[idx],
            datasets_dir / f"normalized_{name.replace('_idx','')}_targets.pkl",
        )


def write_metrics_and_plots(
    *,
    datasets_dir: Path,
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    split: Dict[str, np.ndarray],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    tools: Sequence[str] = TOOLS_DEFAULT,
) -> None:
    plot_estimates_vs_truth_grid_multi_rep(
        features_df=features_df,
        targets_df=targets_df,
        tools=tools,
        params=None,
        figsize_per_panel=(3.2, 3.0),
        out_path=datasets_dir / "features_scatterplot.png",
        colorize_reps_tools=("momentsLD",),
    )

    common_params = infer_common_params(features_df, targets_df, tools)
    metrics_all: Dict[str, Dict[str, Any]] = {}

    for tool in tools:
        metrics = compute_split_metrics_for_tool(
            features_df,
            targets_df,
            split["train_idx"],
            split["val_idx"],
            tool=tool,
            params=common_params,
            mu=mu,
            sigma=sigma,
            normalized=True,
        )
        metrics_all[tool] = metrics
        dump_json(metrics, datasets_dir / f"metrics_{tool}.json", indent=4)

    dump_json(metrics_all, datasets_dir / "metrics_all.json", indent=4)

    title_val = "Normalized MSE by parameter (Validation; replicate-avg per simulation)"
    title_train = "Normalized MSE by parameter (Training; replicate-avg per simulation)"

    plot_mse_bars_with_sem(
        features_df,
        targets_df,
        split["val_idx"],
        tools=tools,
        params=common_params,
        mu=mu,
        sigma=sigma,
        normalized=True,
        out_path=datasets_dir / "mse_bars_val_normalized.png",
        title=title_val,
    )
    plot_mse_bars_with_sem(
        features_df,
        targets_df,
        split["train_idx"],
        tools=tools,
        params=common_params,
        mu=mu,
        sigma=sigma,
        normalized=True,
        out_path=datasets_dir / "mse_bars_train_normalized.png",
        title=title_train,
    )


# =============================================================================
# One-call pipeline entrypoint
# =============================================================================


def build_modeling_datasets(
    *,
    experiment_config_path: Path,
    out_root: Path,
    tol_rel: float = 1e-9,
    tol_abs: float = 0.0,
    zmax: float = 6.0,
    preview_rows: int = -1,
    use_fim_features_override: bool | None = None,
    use_residuals_override: bool | None = None,
    feature_source: str = "inference",
    exclude_sims: set | None = None,
    only_sims: set | None = None,
) -> Path:
    """
    End-to-end dataset build:
      - load cfg
      - load feature/target rows from disk
      - outlier filter (once)
      - normalize
      - split train/tune/val
      - write pickles + indices + metrics + plots
    Returns datasets_dir.
    """
    cfg_raw = load_json(experiment_config_path)

    model = str(cfg_raw["demographic_model"])
    n_sims = int(cfg_raw["num_draws"])
    seed = int(cfg_raw.get("seed", 42))

    train_pct = float(cfg_raw.get("training_percentage", 0.8))
    tune_pct = float(cfg_raw.get("tune_percentage", 0.1))
    if train_pct + tune_pct >= 1.0:
        raise ValueError("training_percentage + tune_percentage must be < 1.0")

    use_fim_features = bool(cfg_raw.get("use_fim_features", False))
    use_residuals = bool(cfg_raw.get("use_residuals", False))
    if use_fim_features_override is not None:
        use_fim_features = bool(use_fim_features_override)
    if use_residuals_override is not None:
        use_residuals = bool(use_residuals_override)
    residual_engines = norm_resid_engines(cfg_raw.get("residual_engines", "moments"))

    priors = cfg_raw["priors"]
    mu, sigma = prior_stats(priors)

    sim_basedir = Path(f"experiments/{model}/simulations")
    infer_basedir = Path(f"experiments/{model}/inferences")

    cfg = DatasetBuildConfig(
        model=model,
        n_sims=n_sims,
        use_fim_features=use_fim_features,
        use_residuals=use_residuals,
        residual_engines=residual_engines,
        priors=priors,
        seed=seed,
        train_pct=train_pct,
        tune_pct=tune_pct,
        feature_source=feature_source,
        ld_subdir=momentsld_subdir(cfg_raw),
        inferences_name=all_inferences_name(cfg_raw),
    )

    feat_df, targ_df = build_feature_target_tables(
        cfg,
        sim_basedir=sim_basedir,
        infer_basedir=infer_basedir,
        exclude_sims=exclude_sims,
        only_sims=only_sims,
    )
    if len(feat_df) == 0:
        raise RuntimeError(
            "No rows loaded (did you generate inferences + sampled_params.pkl?)."
        )

    datasets_dir = out_root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    of_cfg = OutlierFilterConfig(
        tol_rel=tol_rel, tol_abs=tol_abs, zmax=zmax, preview_rows=preview_rows
    )
    feat_df, targ_df, keep_mask, outliers_df = filter_extreme_outliers(
        feat_df, targ_df, priors, mu, sigma, of_cfg, save_dir=datasets_dir
    )
    if len(feat_df) == 0:
        raise RuntimeError("All rows were dropped as outliers; nothing to write.")

    split = split_indices(
        feat_df.index.to_numpy(),
        seed=seed,
        train_pct=train_pct,
        tune_pct=tune_pct,
    )

    # SFSres_*/FIM_element_* columns aren't tool/param/rep columns, so
    # normalise_df's prior-based z-score never touches them (see base_param) --
    # they'd otherwise stay at their raw, unbounded scale (residuals can run
    # into the hundreds of thousands) right next to O(1) z-scored parameter
    # features. Standardize them empirically instead, fit on the train split
    # only (avoiding tune/val leakage) and reused for tune/val here and for
    # the real-data row later.
    emp_mu, emp_sigma = empirical_stats_for_prefixes(feat_df.loc[split["train_idx"]])
    dump_json(
        {"mu": emp_mu, "sigma": emp_sigma},
        datasets_dir / "empirical_norm_stats.json",
    )

    feat_norm_df = normalise_df(feat_df, mu, sigma, emp_mu=emp_mu, emp_sigma=emp_sigma)
    # Demographic targets: log10 z-score from the priors. BGS coverage target:
    # LINEAR z-score from selection.coverage_percent (it is sampled linearly-
    # uniformly; see coverage_stats). predict_real_data.py inverts both.
    cov_mu, cov_sigma = coverage_stats(cfg_raw)
    targ_norm_df = normalise_df(
        targ_df, mu, sigma, emp_mu=cov_mu, emp_sigma=cov_sigma
    )

    write_dataset_pickles(
        datasets_dir=datasets_dir,
        features_df=feat_df,
        targets_df=targ_df,
        features_norm_df=feat_norm_df,
        targets_norm_df=targ_norm_df,
        split=split,
    )

    # Per-tool estimate-vs-truth metrics/plots only exist for inference
    # features; the raw-feature baselines have no tool estimates to score.
    if feature_source != "inference":
        return datasets_dir

    write_metrics_and_plots(
        datasets_dir=datasets_dir,
        features_df=feat_df,
        targets_df=targ_df,
        split=split,
        mu=mu,
        sigma=sigma,
        tools=TOOLS_DEFAULT,
    )

    return datasets_dir
