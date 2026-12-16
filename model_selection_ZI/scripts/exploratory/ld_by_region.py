# Long-range LD along Chr2R, region by region
'''
Is the extra long-range LD in ZI coming from a few places on Chr2R (hotspots:
a sweep, or a chunk shared by a few flies), or from everywhere (spread evenly:
something about the sample, like hidden subgroups or mixing)?

These will be the steps:
    1. Load the per-window LD sums of the ZI data (142 windows of 100 kb, the same
       files the fitted LD curves were built from) and each window's position.
       Check: adding up all windows gives back the fitted LD curves.
    2. Group the windows into ~1 Mb chunks (10 neighboring windows each).
    3. For each chunk, one number per statistic: long-range sigma_Dz and sigma_D^2
       = (sum of Dz) / (sum of pi2) over the chunk's windows and the long-range r bins.
       Add up first, then divide, as momentsLD does for the whole chromosome.
    4. Error bar per chunk: bootstrap over its windows (draw its windows at random,
       with repeats, recompute, 1,000 times; keep the middle 95%).
    5. Plot the chunks along Chr2R, with the whole-Chr2R value and the LD best fit's
       prediction for reference. Save everything to results/data_checks/ld_by_region/.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import pickle
import subprocess

import numpy as np
import matplotlib.pyplot as plt

import ld_data
from ld_data import REPO_ROOT, RESULTS_DIR, load_fit, save_fit
from models import MODELS
from plotting import tidy, INK, MUTED, ORANGE

OUT_DIR = RESULTS_DIR / "data_checks" / "ld_by_region"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# The per-window LD sums behind the fitted ZI LD (sex-averaged map).
LD_STATS_DIR = REPO_ROOT / "ghost_ld" / "data" / "imported" / "ZI_FR" / "sexavg" / "LD_stats"
# The window VCFs those sums were computed from: only used to read each window's position.
WINDOW_VCF_DIR = REPO_ROOT / "factorial_ld" / "results" / "ZI_FR" / "sexavg" / "ld" / "windows"
POSITIONS = OUT_DIR / "window_positions.tsv"     # cached: reading 142 VCFs takes a while

WINDOWS_PER_CHUNK = 10        # 10 x 100 kb = ~1 Mb
LONG_R_MIN = 1e-4             # "long range" = r bins starting at 1e-4 or above
N_BOOT = 1000
rng = np.random.default_rng(42)

# Step 1: Per-window LD sums and positions
files = sorted(LD_STATS_DIR.glob("LD_stats_window_*.pkl"), key=lambda p: int(p.stem.split("_")[-1]))
n_win = len(files)
first = pickle.load(open(files[0], "rb"))
bins = [(float(lo), float(hi)) for lo, hi in first["bins"]]
names = list(first["stats"][0])
i_DD, i_Dz, i_pi2 = names.index("DD_0_0"), names.index("Dz_0_0_0"), names.index("pi2_0_0_0_0")   # ZI = pop 0

# sums[w, b, k]: window w, r bin b, statistic k (DD, Dz, pi2)
sums = np.zeros((n_win, len(bins), 3))
for w, f in enumerate(files):
    with open(f, "rb") as fh:
        d = pickle.load(fh)
    for b in range(len(bins)):
        sums[w, b] = np.asarray(d["sums"][b])[[i_DD, i_Dz, i_pi2]]

if not POSITIONS.exists():
    lines = ["window\tfirst_pos\tlast_pos"]
    for w in range(n_win):
        pos = subprocess.check_output(
            f"bcftools query -f '%POS\\n' {WINDOW_VCF_DIR}/window_{w}.vcf.gz | sed -n '1p;$p'",
            shell=True).decode().split()
        lines.append(f"{w}\t{pos[0]}\t{pos[-1]}")
    POSITIONS.write_text("\n".join(lines) + "\n")
pos = np.loadtxt(POSITIONS, skiprows=1, dtype=int)
mid_mb = (pos[:, 1] + pos[:, 2]) / 2 / 1e6           # middle of each window, in Mb

# Check: all windows added up = the LD curves the models were fit to.
data = ld_data.load_ld_data()
fitted_bins = [bins.index((float(lo), float(hi))) for lo, hi in data["mv"]["bins"]]
total = sums[:, fitted_bins].sum(axis=0)
for k, stat in ((0, "DD"), (1, "Dz")):
    assert np.allclose(total[:, k] / total[:, 2], data["emp"][stat], rtol=1e-6), f"{stat} does not match"
print(f"Check passed: the {n_win} windows add up to the fitted ZI LD curves.")

# Step 2: Chunks of 10 neighboring windows (the last 2 windows join the last chunk)
n_chunks = n_win // WINDOWS_PER_CHUNK
chunk_of = np.minimum(np.arange(n_win) // WINDOWS_PER_CHUNK, n_chunks - 1)

# Step 3: One long-range number per chunk and statistic
long_bins = [b for b, (lo, hi) in enumerate(bins) if lo >= LONG_R_MIN * (1 - 1e-6)]
long = sums[:, long_bins].sum(axis=1)                # [window, (DD, Dz, pi2)], long-range bins added up
print(f"Long range: {len(long_bins)} r bins, r from {bins[long_bins[0]][0]:g} to {bins[long_bins[-1]][1]:g}")


def sigma(rows: np.ndarray) -> np.ndarray:
    """(sigma_D^2, sigma_Dz) from summed rows: add up first, then divide by pi2."""
    s = rows.sum(axis=-2)
    return s[..., :2] / s[..., 2:3]


chunks = []
for c in range(n_chunks):
    w = np.flatnonzero(chunk_of == c)
    value = sigma(long[w])
    # Step 4: bootstrap -- all 1,000 rounds at once: a (1000 x n) table of random window picks
    picks = rng.choice(w, size=(N_BOOT, len(w)), replace=True)
    boot = sigma(long[picks])                         # (1000, 2)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    chunks.append({"chunk": c, "windows": w.tolist(),
                   "start_mb": float(pos[w[0], 1] / 1e6), "end_mb": float(pos[w[-1], 2] / 1e6),
                   "mid_mb": float(mid_mb[w].mean()),
                   "sigma_DD": float(value[0]), "sigma_DD_95": [float(lo[0]), float(hi[0])],
                   "sigma_Dz": float(value[1]), "sigma_Dz_95": [float(lo[1]), float(hi[1])]})

# Reference 1: the whole of Chr2R, same calculation
whole = sigma(long)
# Reference 2: the LD best fit (size change). The model gives sigma per r bin; combine the
# long-range bins with the data's pi2 as weights, the same way the data's bins are combined.
ld_fit = load_fit(RESULTS_DIR / "size_change" / "ld_fit" / "fit.pkl")
model_fn, _ = MODELS["size_change"]
r_edges = np.array([bins[long_bins[0]][0]] + [bins[b][1] for b in long_bins])
curve = ld_data.ld_curve(model_fn, ld_fit["best_params"], r_edges)
pi2_w = sums[:, long_bins, 2].sum(axis=0)
model = {"DD": float(np.sum(curve["DD"] * pi2_w) / pi2_w.sum()),
         "Dz": float(np.sum(curve["Dz"] * pi2_w) / pi2_w.sum())}

print(f"\nLong-range values (whole Chr2R: sigma_D^2 = {whole[0]:.2e}, sigma_Dz = {whole[1]:.2e}; "
      f"LD best fit predicts sigma_D^2 = {model['DD']:.2e}, sigma_Dz = {model['Dz']:.2e})")
for ch in chunks:
    print(f"  {ch['start_mb']:5.2f}-{ch['end_mb']:5.2f} Mb   sigma_D^2 = {ch['sigma_DD']:.2e} "
          f"[{ch['sigma_DD_95'][0]:.2e}, {ch['sigma_DD_95'][1]:.2e}]   sigma_Dz = {ch['sigma_Dz']:.2e} "
          f"[{ch['sigma_Dz_95'][0]:.2e}, {ch['sigma_Dz_95'][1]:.2e}]")

save_fit({
    "ld_stats_dir": str(LD_STATS_DIR), "long_r_bins": [bins[b] for b in long_bins],
    "windows_per_chunk": WINDOWS_PER_CHUNK, "n_boot": N_BOOT,
    "whole_chr2R": {"sigma_DD": float(whole[0]), "sigma_Dz": float(whole[1])},
    "ld_best_fit_prediction": {"sigma_DD": model["DD"], "sigma_Dz": model["Dz"]},
    "chunks": chunks,
}, OUT_DIR / "ld_by_region.pkl")

# Step 5: Plot
fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"hspace": 0.25})
for ax, (key, label, k) in zip(axes, [("sigma_Dz", r"long-range $\sigma_{Dz}$", 1),
                                      ("sigma_DD", r"long-range $\sigma_D^2$", 0)]):
    x = np.array([ch["mid_mb"] for ch in chunks])
    y = np.array([ch[key] for ch in chunks])
    lo = np.array([ch[key + "_95"][0] for ch in chunks])
    hi = np.array([ch[key + "_95"][1] for ch in chunks])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=6, color=INK, elinewidth=1.2, capsize=0, zorder=3)
    ax.axhline(whole[k], color=MUTED, lw=1.2, zorder=1)
    ax.axhline(model["Dz" if k == 1 else "DD"], color=ORANGE, lw=1.6, zorder=1)
    # Labels at the right; the upper line's label sits above it, the lower one's below it.
    m = model["Dz" if k == 1 else "DD"]
    upper_is_whole = whole[k] >= m
    ax.text(20.6, whole[k], "whole Chr2R", color=MUTED, fontsize=9,
            va="bottom" if upper_is_whole else "top")
    ax.text(20.6, m, "LD best fit\n(size change)", color=ORANGE, fontsize=9,
            va="top" if upper_is_whole else "bottom")
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
    tidy(ax)
    ax.grid(axis="x", visible=False)
axes[1].set_xlabel("position on Chr2R (Mb), ~1 Mb chunks")
axes[0].set_xlim(5.8, 20.5)
fig.suptitle(f"ZI long-range LD (r ≥ {LONG_R_MIN:g}) along Chr2R, with 95% bootstrap ranges",
             x=0.02, ha="left", fontsize=12)
out_png = OUT_DIR / "ld_by_region.png"
fig.savefig(out_png, dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved", out_png)
