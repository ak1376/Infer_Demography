"""
The finished simulations' SFS next to the real ZI SFS (both projected to the
config's `projection`, 40), to see whether the prior produces data like the real data.

Reads results/<model>/sim_study/sims/replicate_<i>/sfs.pkl (whatever has finished)
and the real ZI SFS (sfs_data.load_sfs). Writes to results/<model>/sim_study/sims/:
  sfs_vs_real.png   left: SNP counts per derived-allele count (log scale);
                    right: the same as a fraction of all SNPs (shape only)
  sfs_vs_real.csv   per simulation: SNPs, SNPs / real, singleton fraction,
                    Tajima's D, and the true parameters

Usage: python sim_sfs_vs_real.py      (rerun any time; uses what has finished)
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sfs_data import load_sfs
from sims_common import load_config, sims_dir, load_pkl


def tajimas_d(sfs: np.ndarray) -> float:
    """Tajima's D from an unfolded SFS (index = derived count, 0..n)."""
    n = len(sfs) - 1
    k = np.arange(1, n)
    xi = sfs[1:-1]
    S = xi.sum()
    pi = np.sum(k * (n - k) * xi) / (n * (n - 1) / 2)
    a1 = np.sum(1 / np.arange(1, n))
    a2 = np.sum(1 / np.arange(1, n) ** 2)
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n * n + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / a1 ** 2
    e1, e2 = c1 / a1, c2 / (a1 ** 2 + a2)
    return float((pi - S / a1) / np.sqrt(e1 * S + e2 * S * (S - 1)))


def main():
    cfg = load_config()
    real = load_sfs(n=int(cfg["projection"]))["obs"]
    n = len(real) - 1
    k = np.arange(1, n)
    sims = []
    for p in sorted(sims_dir(cfg).glob("replicate_*/sfs.pkl"), key=lambda p: int(p.parent.name.split("_")[1])):
        obs = np.asarray(load_pkl(p)["sfs"].data, dtype=float)
        true = json.loads((p.parent / "true_params.json").read_text())
        sims.append((int(p.parent.name.split("_")[1]), obs, true))
    if not sims:
        raise SystemExit("no finished simulations yet")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, frac in zip(axes, (False, True)):
        for _, obs, _ in sims:
            y = obs[1:-1] / obs[1:-1].sum() if frac else obs[1:-1]
            ax.plot(k, y, color="0.6", lw=1, alpha=0.7)
        y = real[1:-1] / real[1:-1].sum() if frac else real[1:-1]
        ax.plot(k, y, color="#c2410c", lw=2.5, marker="o", ms=4, zorder=5)
        ax.set_yscale("log")
        ax.set_xlabel(f"derived allele count (of {n})")
        ax.set_ylabel("fraction of SNPs" if frac else "number of SNPs")
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("SNP counts")
    axes[1].set_title("Shape (each SFS divided by its total)")
    axes[0].plot([], [], color="0.6", lw=1, label=f"simulations from the prior ({len(sims)})")
    axes[0].plot([], [], color="#c2410c", lw=2.5, marker="o", ms=4, label="ZI data")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle(f"{cfg['model']}: simulated vs. real ZI SFS (Chr2R, projected to {n})", fontsize=11)
    fig.tight_layout()
    out = sims_dir(cfg) / "sfs_vs_real.png"
    fig.savefig(out, dpi=150)
    print("Saved", out)

    rows = [{"dataset": "real", "snps": real[1:-1].sum(), "snps_over_real": 1.0,
             "singleton_frac": real[1] / real[1:-1].sum(), "tajimas_d": tajimas_d(real)}]
    for i, obs, true in sims:
        rows.append({"dataset": i, "snps": obs[1:-1].sum(), "snps_over_real": obs[1:-1].sum() / real[1:-1].sum(),
                     "singleton_frac": obs[1] / obs[1:-1].sum(), "tajimas_d": tajimas_d(obs), **true})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(sims_dir(cfg) / "sfs_vs_real.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'dataset':>8} {'SNPs':>10} {'x real':>7} {'singl.':>7} {'TajD':>6}   N_ANC   N_recent  T_change   N_ghost   T_split   T_pulse      f        m")
    for r in rows:
        line = (f"{str(r['dataset']):>8} {r['snps']:>10,.0f} {r['snps_over_real']:>7.2f} "
                f"{r['singleton_frac']:>7.1%} {r['tajimas_d']:>6.2f}")
        if r["dataset"] != "real":
            line += (f" {r['N_ANC']:>9,.0f} {r['N_recent']:>10,.0f} {r['T_change']:>9,.0f} {r['N_ghost']:>9,.0f}"
                     f" {r['T_split']:>9,.0f} {r['u'] * r['T_split']:>9,.0f} {r['f']:>7.3f} {r['m']:>8.1e}")
        print(line)


if __name__ == "__main__":
    main()
