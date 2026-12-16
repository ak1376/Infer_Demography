# PCA of the ZI flies on Chr2R
'''
Do the 173 ZI flies form one group, or are there hidden subgroups / outlier flies?
(Subgroups or mixing would add long-range LD everywhere on the chromosome.)

These will be the steps:
    1. Read the ZI genotypes on Chr2R (trimmed region; the same VCF the LD and SFS
       came from). Only Chr2R: none of these flies carries a 2R inversion, while on
       the other arms inversions would dominate the PCA.
    2. Filter SNPs: biallelic, MAF >= 5% among ZI, at most 5% of the 163 main flies
       missing (the 10 heavily masked flies are left out of the PCA itself), then thin
       to one SNP per 10 kb so no single linked chunk dominates.
    3. PCA (each SNP centered and scaled; a missing call is filled with the SNP's
       average, i.e. 0 after centering), on the 163 flies.
    4. Place the 10 left-out flies on the same axes using only their called SNPs.
    5. Plots: PC1 vs PC2 and PC3 vs PC4 (one dot per fly), % variance per PC, and
       each PC's SNP weights along Chr2R (a PC driven by one region = a local
       shared haplotype, not population groups).
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import subprocess

import numpy as np
import matplotlib.pyplot as plt

from ld_data import REPO_ROOT, RESULTS_DIR, save_fit
from plotting import tidy, INK, MUTED, ORANGE, BLUE

OUT_DIR = RESULTS_DIR / "data_checks" / "pca_chr2R"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VCF = REPO_ROOT / "ghost_ld" / "data" / "imported" / "ZI_FR" / "vcf" / "Chr2R.trim.vcf.gz"
POPFILE = REPO_ROOT / "ghost_ld" / "data" / "popfiles" / "ZI.popfile.txt"
# Heavily masked on Chr2R (23-100% of SNPs missing); the same 10 flies as the
# existing excl-... files in real_data_analysis/data/drosophila/ZI173_FR_masked_v2/.
LEFT_OUT = ["ZI213", "ZI218", "ZI240", "ZI264", "ZI286", "ZI313", "ZI353", "ZI397N", "ZI456", "ZI460"]
MAF_MIN = 0.05
THIN_BP = 10_000
MAX_MISSING = 0.05          # largest fraction of the main flies allowed to be missing at a SNP
N_PCS = 10

# Step 1: ZI genotypes (0 = reference allele, 1 = alternative, nan = missing/masked)
flies = [line.split()[0] for line in POPFILE.read_text().splitlines() if line.strip()]
samples = OUT_DIR / "zi_samples.txt"
samples.write_text("\n".join(flies) + "\n")
cmd = (f"bcftools view -S {samples} -m2 -M2 -v snps {VCF} -Ou "
       f"| bcftools view -q {MAF_MIN}:minor -Ou "            # MAF among the ZI flies kept by -S
       f"| bcftools query -f '%POS[\\t%GT]\\n'")
print("Reading genotypes (MAF filter in bcftools) ...")
lines = subprocess.check_output(cmd, shell=True).decode().splitlines()
pos = np.array([int(l.split("\t", 1)[0]) for l in lines])
gt = np.array([l.split("\t")[1:] for l in lines])
G = np.where(gt == "1", 1.0, np.where(gt == "0", 0.0, np.nan)).T      # flies x SNPs
print(f"{len(flies)} ZI flies, {G.shape[1]:,} SNPs with MAF >= {MAF_MIN:.0%}")

# Step 2: filters
main = np.array([f not in LEFT_OUT for f in flies])
mostly_called = np.isnan(G[main]).mean(axis=0) <= MAX_MISSING   # at most 5% of the main flies missing
p = np.nanmean(G[main], axis=0)
common = np.minimum(p, 1 - p) >= MAF_MIN                  # MAF again, among the 163 main flies only
ok = np.flatnonzero(mostly_called & common)
# Thin: the first passing SNP in each 10 kb stretch
_, first_in_bin = np.unique(pos[ok] // THIN_BP, return_index=True)
keep = ok[first_in_bin]
print(f"After '<= {MAX_MISSING:.0%} missing in the {main.sum()} main flies' + MAF: {len(ok):,} SNPs; "
      f"after thinning to 1 per {THIN_BP // 1000} kb: {len(keep):,} SNPs")

# Step 3: PCA on the main flies. Each SNP centered and scaled by sqrt(p(1-p));
# a missing call becomes 0 (= the SNP's average).
X = G[np.ix_(main, keep)]
p = np.nanmean(X, axis=0)
scale = np.sqrt(p * (1 - p))
Z = np.nan_to_num((X - p) / scale, nan=0.0)
print(f"Missing calls filled with the SNP average: {np.isnan(X).mean():.2%} of the PCA table")
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
scores_main = U[:, :N_PCS] * S[:N_PCS]
var_frac = S ** 2 / np.sum(S ** 2)
loadings = Vt[:N_PCS]                                     # PC x SNP weights

# Step 4: the 10 left-out flies, from their called SNPs only (missing = average,
# rescaled by the fraction called). Rough for flies with few called SNPs.
Zout = (G[np.ix_(~main, keep)] - p) / scale
called = ~np.isnan(Zout)
frac_called = called.mean(axis=1)
scores_out = (np.where(called, Zout, 0.0) @ loadings.T) / np.maximum(frac_called, 1e-9)[:, None]

names_main = [f for f, m in zip(flies, main) if m]
names_out = [f for f, m in zip(flies, main) if not m]
print("\n% of variation explained, PC1-PC10: " + ", ".join(f"{v:.1%}" for v in var_frac[:N_PCS]))
print("(Real subgroups usually make PC1 stand out well above the others; a flat run of "
      "similar values means no strong structure.)")
for name, sc, fc in zip(names_out, scores_out, frac_called):
    print(f"  left-out {name:7s}: {fc:5.1%} of SNPs called   PC1 {sc[0]:7.2f}  PC2 {sc[1]:7.2f}")

save_fit({
    "vcf": str(VCF), "maf_min": MAF_MIN, "thin_bp": THIN_BP, "max_missing": MAX_MISSING, "left_out": LEFT_OUT,
    "snp_pos": pos[keep], "var_frac": var_frac[:N_PCS],
    "flies": names_main, "scores": scores_main,
    "left_out_flies": names_out, "left_out_scores": scores_out, "left_out_frac_called": frac_called,
    "loadings": loadings,
}, OUT_DIR / "pca.pkl")

# Step 5: plots
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.3})
for ax, (a, b) in zip(axes[:2], [(0, 1), (2, 3)]):
    ax.scatter(scores_main[:, a], scores_main[:, b], s=18, color=BLUE, alpha=0.8, label="ZI flies in the PCA", zorder=3)
    placed = frac_called >= 0.2                         # skip flies with almost nothing called
    ax.scatter(scores_out[placed, a], scores_out[placed, b], s=40, facecolors="none", edgecolors=ORANGE,
               lw=1.4, label="heavily masked flies (placed afterwards)", zorder=4)
    for name, sc in zip(np.array(names_out)[placed], scores_out[placed]):
        ax.annotate(name, (sc[a], sc[b]), fontsize=7, color=ORANGE, xytext=(3, 3), textcoords="offset points")
    # Label the most extreme main flies, so outliers can be named.
    d = np.hypot(scores_main[:, a] / scores_main[:, a].std(), scores_main[:, b] / scores_main[:, b].std())
    for i in np.argsort(-d)[:5]:
        ax.annotate(names_main[i], (scores_main[i, a], scores_main[i, b]), fontsize=7, color=INK,
                    xytext=(3, -8), textcoords="offset points")
    ax.set_xlabel(f"PC{a + 1} ({var_frac[a]:.1%} of variation)")
    ax.set_ylabel(f"PC{b + 1} ({var_frac[b]:.1%} of variation)")
    tidy(ax)
axes[0].legend(frameon=False, fontsize=8, loc="best")

ax = axes[2]
ax.bar(np.arange(1, N_PCS + 1), var_frac[:N_PCS] * 100, color=MUTED, zorder=2)
ax.set_xlabel("PC")
ax.set_ylabel("% of variation")
ax.set_xticks(np.arange(1, N_PCS + 1))
tidy(ax)
ax.grid(axis="x", visible=False)
fig.suptitle(f"PCA of ZI flies, Chr2R ({len(keep):,} SNPs, MAF ≥ {MAF_MIN:.0%}, ≤ {MAX_MISSING:.0%} missing, 1 per {THIN_BP // 1000} kb, "
             f"{main.sum()} flies)", x=0.02, ha="left", fontsize=12)
fig.savefig(OUT_DIR / "pca.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved", OUT_DIR / "pca.png")

# Where along Chr2R each PC's weight comes from
fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True, gridspec_kw={"hspace": 0.35})
for k, ax in enumerate(axes):
    ax.plot(pos[keep] / 1e6, loadings[k] ** 2 * 100, ".", ms=2.5, color=BLUE)
    ax.set_ylabel(f"PC{k + 1}\n% weight", fontsize=9)
    tidy(ax)
    ax.grid(axis="x", visible=False)
axes[-1].set_xlabel("position on Chr2R (Mb)")
fig.suptitle("Where each PC's SNP weight sits on Chr2R (spread out = genome-wide; one pile = one region)",
             x=0.02, ha="left", fontsize=11)
fig.savefig(OUT_DIR / "pc_weights_along_chr2R.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved", OUT_DIR / "pc_weights_along_chr2R.png")
