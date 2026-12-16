"""Plotting helpers for the ZI model-selection scripts."""
from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#2b2b2b", "#5a5a5a", "#e6e6e6"
ORANGE, BLUE, AQUA, FAINT = "#e8590c", "#2370cd", "#0b9a8d", "#c9c9c9"
BEST_COLORS = [ORANGE, BLUE, AQUA]   # used in order for the best_curves lines

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK,
})


def tidy(ax):
    """Light grid, no top/right border."""
    ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_ld_fit(
    r_mids: np.ndarray,
    emp: Dict[str, np.ndarray],
    emp_se: Dict[str, np.ndarray],
    curves: Dict[float, Dict[str, np.ndarray]],
    best_curves: Dict[str, Dict[str, np.ndarray]],
    title: str,
    out_png: Path,
) -> None:
    """
    Two panels (sigma_D^2, sigma_Dz): the data as black points with 95% error bars,
    one colored line per entry in best_curves, the other sizes as faint gray lines.

    r_mids      middle of each r bin (x-axis)
    emp         data, {"DD": array, "Dz": array}, one value per r bin
    emp_se      standard errors of the data, same shape as emp
    curves      {N: {"DD": array, "Dz": array}} for the gray lines
    best_curves {legend label: {"DD": array, "Dz": array}}, drawn orange, blue, teal
    """
    N_values = sorted(curves)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.25})

    for ax, (stat, panel_title) in zip(axes, [("DD", r"$\sigma_D^2$"), ("Dz", r"$\sigma_{Dz}$")]):
        for N in N_values:
            ax.plot(r_mids, curves[N][stat], color=FAINT, lw=1, zorder=1)
        for (label, c), col in zip(best_curves.items(), BEST_COLORS):
            ax.plot(r_mids, c[stat], color=col, lw=2.2 if col == ORANGE else 1.6,
                    zorder=2.5 if col == ORANGE else 2, label=label)
        ax.errorbar(r_mids, emp[stat], yerr=1.96 * emp_se[stat], fmt="o", ms=4.5,
                    color="#1a1a1a", elinewidth=1, capsize=0, zorder=3,
                    label="ZI data (±95% CI)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r (recombination distance, bin middle)")
        ax.set_title(panel_title, loc="left")
        tidy(ax)

    axes[0].plot([], [], color=FAINT, lw=1,
                 label=f"other sizes ({N_values[0]:,.0f} to {N_values[-1]:,.0f})")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def plot_best_fit(
    r_mids: np.ndarray,
    emp: Dict[str, np.ndarray],
    emp_se: Dict[str, np.ndarray],
    fit_curve: Dict[str, np.ndarray],
    fit_label: str,
    title: str,
    out_png: Path,
) -> None:
    """
    Two panels (sigma_D^2, sigma_Dz): the data as black points with 95% error bars
    and the best-fit model as one orange line.

    fit_curve   {"DD": array, "Dz": array}, the model's expected LD per r bin
    fit_label   legend text for the model line
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.25})

    for ax, (stat, panel_title) in zip(axes, [("DD", r"$\sigma_D^2$"), ("Dz", r"$\sigma_{Dz}$")]):
        ax.plot(r_mids, fit_curve[stat], color=ORANGE, lw=2.2, zorder=2, label=fit_label)
        ax.errorbar(r_mids, emp[stat], yerr=1.96 * emp_se[stat], fmt="o", ms=4.5,
                    color="#1a1a1a", elinewidth=1, capsize=0, zorder=3,
                    label="ZI data (±95% CI)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r (recombination distance, bin middle)")
        ax.set_title(panel_title, loc="left")
        tidy(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def plot_profile(
    N_grid: np.ndarray,
    delta_ll: np.ndarray,
    best_N: float,
    param_name: str,
    title: str,
    out_png: Path,
) -> None:
    """
    Profile likelihood for one parameter: logL(N) - best logL against N.
    0 at the best value; the steeper the drop on either side, the better
    the data pin the parameter down.

    delta_ll    logL(N) - best logL, one value per entry of N_grid (<= 0)
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(N_grid, delta_ll, color=ORANGE, lw=2.2, zorder=2)
    ax.plot(best_N, 0, "o", ms=7, color=ORANGE, mec="white", mew=1.5, zorder=3)
    ax.annotate(f"best {param_name} = {best_N:,.0f}",
                (best_N, 0), textcoords="offset points", xytext=(10, -18),
                fontsize=8, color=INK)
    ax.set_xscale("log")
    # y: even spacing between 0 and -1, log spacing beyond, so both the peak and
    # the very poor fits far from it are visible.
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlim(N_grid[0], N_grid[-1])
    ax.set_ylim(top=0.5)        # nothing can score above the best (0)
    ax.set_xlabel(param_name)
    ax.set_ylabel("how much worse than the best fit\n(log-likelihood \u2212 best log-likelihood)")
    ax.set_title(title, loc="left")
    tidy(ax)
    ax.grid(False, axis="x")   # only horizontal grid lines

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def plot_curves_vs_data(
    r_mids: np.ndarray,
    emp: Dict[str, np.ndarray],
    emp_se: Dict[str, np.ndarray],
    curves: Dict[str, Dict[str, np.ndarray]],
    title: str,
    out_png: Path,
    colors=None,
) -> None:
    """
    Two panels (sigma_D^2, sigma_Dz): the data as black points with 95% error bars,
    and one colored line per entry in `curves` ({legend label: {"DD": array, "Dz": array}}).
    """
    colors = colors or [ORANGE, BLUE, AQUA, "#7048e8", "#8a8a8a"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.25})

    for ax, (stat, panel_title) in zip(axes, [("DD", r"$\sigma_D^2$"), ("Dz", r"$\sigma_{Dz}$")]):
        for (label, c), col in zip(curves.items(), colors):
            ax.plot(r_mids, c[stat], color=col, lw=2.0, zorder=2, label=label)
        ax.errorbar(r_mids, emp[stat], yerr=1.96 * emp_se[stat], fmt="o", ms=4.5,
                    color="#1a1a1a", elinewidth=1, capsize=0, zorder=3,
                    label="ZI data (±95% CI)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r (recombination distance, bin middle)")
        ax.set_title(panel_title, loc="left")
        tidy(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def plot_sfs_check(
    obs: np.ndarray,
    expected: Dict[str, np.ndarray],
    title: str,
    out_png: Path,
    colors=None,
) -> None:
    """
    Observed SFS vs. the SFS each model predicts.

    obs       observed SNP counts per derived-allele count (index 0..n; 0 and n are not plotted)
    expected  {legend label: expected SNP counts, same length as obs}

    Top: SNP counts (log y). Bottom: (observed - expected) / sqrt(expected) per entry,
    i.e. how many Poisson standard deviations the model is off. 0 = perfect.
    """
    colors = colors or [ORANGE, "#8a8a8a", BLUE, AQUA]
    n = len(obs) - 1
    i = np.arange(1, n)

    fig, (ax, rx) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.6], "hspace": 0.08})
    ax.plot(i, obs[1:n], "o", ms=3.2, color="#1a1a1a", zorder=3, label="ZI data")
    for (label, e), col in zip(expected.items(), colors):
        ax.plot(i, e[1:n], color=col, lw=2.0, zorder=2, label=label)
        rx.plot(i, (obs[1:n] - e[1:n]) / np.sqrt(e[1:n]), color=col, lw=1.6)
    ax.set_yscale("log")
    ax.set_ylabel("number of SNPs")
    rx.axhline(0, color=MUTED, lw=0.8)
    rx.set_yscale("symlog", linthresh=10)
    rx.set_ylabel("(data − model) / √model")
    rx.set_xlabel(f"derived allele count (out of {n} ZI chromosomes)")
    for a in (ax, rx):
        tidy(a)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)


def plot_sfs_lines(
    obs: np.ndarray,
    expected: Dict[str, np.ndarray],
    title: str,
    out_png: Path,
    colors=None,
    label_x: int = 100,
) -> None:
    """
    One clean panel: % of all SNPs at each derived-allele count, the data as black
    dots and each model as a labeled line (no legend, no residual panel).

    obs       observed SNP counts per derived-allele count (index 0..n; 0 and n not plotted)
    expected  {line label: expected SNP counts, same length as obs}
    Each line is turned into percentages on its own, so only the SHAPE is compared.
    """
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    colors = colors or [ORANGE, "#8a8a8a", BLUE, AQUA]
    n = len(obs) - 1
    i = np.arange(1, n)
    pct = lambda s: s[1:n] / s[1:n].sum() * 100

    # label_x: one position for all lines, or one per line (lines that overlap need their own)
    label_xs = list(label_x) if isinstance(label_x, (list, tuple)) else [label_x] * len(expected)
    label_xs = [min(x, n - 1) for x in label_xs]    # small samples (e.g. 40 chromosomes)
    data_x = min(60, int(0.4 * n))                  # where "ZI data" is written
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (label, e), col, label_x in zip(expected.items(), colors, label_xs):
        y = pct(e)
        ax.plot(i, y, color=col, lw=2.2, zorder=2)
        if n >= 100:      # 150 chromosomes: centered just above the line
            ax.text(label_x, y[label_x - 1] * 1.3, label, color=col, ha="center", va="bottom", fontsize=10)
        else:             # few chromosomes: the label is long next to the axis, so start it at label_x and
                          # lift it clear; the line falls to the right, away from the text
            ax.text(label_x, y[label_x - 1] * 1.9, label, color=col, ha="left", va="bottom", fontsize=10)
    o = pct(obs)
    ax.plot(i, o, "o", ms=3, color=INK, zorder=3)
    ax.text(data_x, o[data_x - 1] * 0.6, "ZI data", color=INK, ha="center", va="top", fontsize=10)

    ax.set_yscale("log")
    ax.set_xlim(0, n + 1)
    lo = min(min(pct(e).min() for e in expected.values()), o.min())
    ticks = [t for t in [100, 10, 1, 0.1, 0.01, 0.001] if t >= lo / 2]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}%" for t in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(f"how many of the {n} ZI chromosomes carry the variant")
    ax.set_ylabel("% of all SNPs")
    ax.set_title(title, loc="left")
    tidy(ax)
    ax.grid(axis="x", visible=False)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out_png)
