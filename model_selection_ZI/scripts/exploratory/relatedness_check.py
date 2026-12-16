# Pairwise relatedness check: do some ZI flies share chunks of Chr2R?
'''
Related flies share chunks of chromosome from a recent common ancestor; in those
chunks the two flies are almost identical. Shared chunks make far-apart SNPs
travel together, i.e. extra long-range LD. Andy's masking already hid the most
extreme sharing (pairs under 0.05% difference in 500 kb windows); this looks for
weaker sharing that may remain.

These will be the steps:
    1. Read the ZI genotypes on Chr2R (trimmed region, after Andy's masking: the
       same VCF the LD and SFS came from). All biallelic SNPs, rare ones included.
    2. Cut Chr2R into 500 kb pieces, moved along by 100 kb (as Andy did). For every
       pair of flies and every piece: the fraction of SNPs where the two differ,
       out of the SNPs called in both.
    3. Compare each pair with the typical (median) pair in the same piece:
       1 = ordinary, well below 1 = unusually similar (a shared chunk).
    4. Summaries and plots:
         - the most similar pairs, and how many pieces each shares
         - for the top pairs, their similarity along Chr2R
         - along Chr2R, how many pairs share each piece, next to the long-range
           LD per region (ld_by_region.py)
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import subprocess
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt

from ld_data import REPO_ROOT, RESULTS_DIR, save_fit, load_fit
from plotting import tidy, INK, MUTED, ORANGE, BLUE

OUT_DIR = RESULTS_DIR / "data_checks" / "relatedness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VCF = REPO_ROOT / "ghost_ld" / "data" / "imported" / "ZI_FR" / "vcf" / "Chr2R.trim.vcf.gz"
POPFILE = REPO_ROOT / "ghost_ld" / "data" / "popfiles" / "ZI.popfile.txt"
TRIM = (6_063_980, 20_322_335)
WINDOW_BP, STEP_BP = 500_000, 100_000       # as in Andy's IBD search
MIN_CALLED = 0.5        # a pair needs >= 50% of the piece's SNPs called in both, else the piece is skipped
SHARED = 0.2            # "shared chunk": pair differs at < 20% of the typical pair's rate (5x more similar)
LOOSE = 0.5             # looser: < half the typical difference (used for the "where" plot)
N_TOP = 8               # top pairs to show along Chr2R

# Step 1: genotypes (A = carries the alternative base, C = called; both flies x SNPs)
flies = [line.split()[0] for line in POPFILE.read_text().splitlines() if line.strip()]
samples = OUT_DIR / "zi_samples.txt"
samples.write_text("\n".join(flies) + "\n")
cmd = (f"bcftools view -S {samples} -m2 -M2 -v snps {VCF} -Ou "
       f"| bcftools view -c 1:minor -Ou "                      # variable among the ZI flies
       f"| bcftools query -f '%POS[\\t%GT]\\n'")
print("Reading genotypes ...")
lines = subprocess.check_output(cmd, shell=True).decode().splitlines()
pos = np.array([int(l.split("\t", 1)[0]) for l in lines])
gt = np.array([l.split("\t")[1:] for l in lines])
C = (gt != ".").T.astype(np.float32)                      # called
A = (gt == "1").T.astype(np.float32)                      # alternative base (and called)
R = C - A                                                 # reference base (and called)
del gt, lines
n = len(flies)
print(f"{n} ZI flies, {len(pos):,} SNPs")

# Step 2: differences per pair, piece by piece
starts = np.arange(TRIM[0], TRIM[1] - WINDOW_BP + 2, STEP_BP)
mids = (starts + WINDOW_BP / 2) / 1e6
iu = np.triu_indices(n, k=1)                              # every pair once
pairs = [(flies[i], flies[j]) for i, j in zip(*iu)]
rate = np.full((len(starts), len(pairs)), np.nan, dtype=np.float32)   # piece x pair
for w, s in enumerate(starts):
    idx = np.flatnonzero((pos >= s) & (pos < s + WINDOW_BP))
    if len(idx) == 0:
        continue
    a, r, c = A[:, idx], R[:, idx], C[:, idx]
    diff = a @ r.T + r @ a.T                              # SNPs where i and j differ (both called)
    both = c @ c.T                                        # SNPs called in both
    d, b = diff[iu], both[iu]
    ok = b >= MIN_CALLED * len(idx)
    rate[w, ok] = d[ok] / b[ok]

# Step 3: relative to the typical pair in the same piece
typical = np.nanmedian(rate, axis=1, keepdims=True)
rel = rate / typical                                      # 1 = ordinary, << 1 = unusually similar

# Step 4: summaries
shared = rel < SHARED                                     # (piece, pair) shared-chunk calls
n_shared = shared.sum(axis=0)                             # pieces shared, per pair
n_checked = np.isfinite(rel).sum(axis=0)
overall = np.nanmedian(rel, axis=0)                       # a pair's typical similarity over Chr2R
lowest = np.nanmin(np.where(np.isfinite(rel), rel, np.inf), axis=0)   # a pair's most similar piece
n_loose = (rel < LOOSE).sum(axis=0)

order = np.lexsort((lowest, -n_loose))                    # most pieces under LOOSE first, then most similar
print(f"\n{len(pairs):,} pairs, {len(starts)} pieces of {WINDOW_BP // 1000} kb (moved by {STEP_BP // 1000} kb)")
print(f"Pairs with at least one shared piece (< {SHARED:.0%} of the typical difference): "
      f"{(n_shared > 0).sum():,}")
print(f"Pairs with at least one piece under {LOOSE:.0%} of the typical difference: {(n_loose > 0).sum():,}")
print("Most similar pairs (pieces overlap, so 5 in a row = ~0.9 Mb):")
for k in order[:15]:
    print(f"  {pairs[k][0]:7s} - {pairs[k][1]:7s}: {n_loose[k]:3d} of {n_checked[k]:3d} pieces under {LOOSE},"
          f" most similar piece {lowest[k]:.2f}, overall {overall[k]:.2f}")
print(f"\nOverall similarity of all pairs: median {np.nanmedian(overall):.2f}, "
      f"lowest 5: {', '.join(f'{x:.2f}' for x in np.sort(overall)[:5])}")

pairs_per_piece = (rel < LOOSE).sum(axis=1)
save_fit({
    "vcf": str(VCF), "window_bp": WINDOW_BP, "step_bp": STEP_BP, "shared_threshold": SHARED,
    "loose_threshold": LOOSE, "min_called": MIN_CALLED, "piece_starts": starts, "pairs": pairs, "lowest": lowest, "n_loose": n_loose,
    "rel": rel, "n_shared": n_shared, "n_checked": n_checked, "overall": overall,
    "pairs_per_piece": pairs_per_piece,
}, OUT_DIR / "relatedness.pkl")

# Plot 1: the top pairs along Chr2R
top = list(order[:N_TOP])
fig, ax = plt.subplots(figsize=(10, 4.5))
colors = plt.cm.tab10(np.arange(len(top)))
for c, k in zip(colors, top):
    ax.plot(mids, rel[:, k], lw=1.4, color=c, label=f"{pairs[k][0]} – {pairs[k][1]} (lowest {lowest[k]:.2f})")
ax.axhline(1, color=MUTED, lw=0.8)
ax.axhline(SHARED, color=INK, lw=0.8)
ax.text(mids[-1], 1, " typical pair", va="center", fontsize=8, color=MUTED)
ax.text(mids[-1], SHARED, " shared-chunk\n cutoff", va="center", fontsize=8, color=INK)
ax.set_ylim(0, 1.6)
ax.set_xlabel("position on Chr2R (Mb), middle of each 500 kb piece")
ax.set_ylabel("difference vs. the typical pair\n(1 = ordinary, near 0 = nearly identical)")
ax.set_title(f"The {N_TOP} most similar pairs of ZI flies along Chr2R", loc="left")
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
tidy(ax)
fig.savefig(OUT_DIR / "top_pairs_along_chr2R.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot 2: how many pairs share each piece, next to long-range LD per region
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"hspace": 0.2})
a1.bar(mids, pairs_per_piece, width=STEP_BP / 1e6 * 0.9, color=BLUE, zorder=2)
a1.set_ylabel(f"pairs under {LOOSE}\nin this piece")
a1.set_title("Where shared chunks are, and where long-range LD is high", loc="left")
tidy(a1); a1.grid(axis="x", visible=False)
region = RESULTS_DIR / "data_checks" / "ld_by_region" / "ld_by_region.pkl"
if region.exists():
    chunks = load_fit(region)["chunks"]
    x = np.array([ch["mid_mb"] for ch in chunks])
    y = np.array([ch["sigma_Dz"] for ch in chunks])
    lo = np.array([ch["sigma_Dz_95"][0] for ch in chunks]); hi = np.array([ch["sigma_Dz_95"][1] for ch in chunks])
    a2.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=5, color=INK, elinewidth=1.1, capsize=0)
    a2.set_ylabel(r"long-range $\sigma_{Dz}$" + "\n(ld_by_region)")
    a2.set_ylim(bottom=0)
tidy(a2); a2.grid(axis="x", visible=False)
a2.set_xlabel("position on Chr2R (Mb)")
fig.savefig(OUT_DIR / "shared_pieces_vs_ld.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Plot 3: every pair's overall similarity
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(overall[np.isfinite(overall)], bins=80, color=MUTED, zorder=2)
ax.set_yscale("log")
ax.set_xlabel("pair's typical difference vs. the typical pair, over Chr2R\n(1 = ordinary, lower = more similar overall)")
ax.set_ylabel("number of pairs")
ax.set_title(f"All {len(pairs):,} pairs of ZI flies", loc="left")
tidy(ax)
fig.savefig(OUT_DIR / "all_pairs_similarity.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved plots to", OUT_DIR)
