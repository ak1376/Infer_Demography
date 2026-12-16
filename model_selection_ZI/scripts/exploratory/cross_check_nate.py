# Cross-check of Nate's ghost-pulse LD fits (from ghost_ld) on the ZI SFS
'''
Nate's one-pulse and two-pulse models were fit to the ZI LD in ghost_ld/ (the same
LD data and 15 r bins as here: re-scoring their best fits with ld_data.score gives
the same logL). This script reads their best fits (read only) and asks what SFS
each predicts, vs. the ZI SFS, as cross_check.py does for the models here.

Nate's models (ghost_ld/ghost_models.py): ZI has size N_ANC until the ghost splits off
at T_split, then N_CO (ZI's size after the split; the name comes from the CO analysis).
The ghost has size N_ghost. One pulse of fraction f at u * T_split; the two-pulse model
adds an older pulse of fraction f2.

These will be the steps:
    1. Load the ZI SFS and the two best fits from ghost_ld.
    2. For each: the expected SFS (theta = 4 * N_ANC * mutation rate * L, as everywhere
       here), its numbers vs. the data, and a plot.
    3. Save to results/nate_pulse_models/cross_check/.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import pickle
import sys

import numpy as np

from ld_data import REPO_ROOT, RESULTS_DIR, save_fit
from plotting import plot_sfs_lines, ORANGE, BLUE
from sfs_data import load_sfs, summarize, _diffusion_sfs   # sfs_data also fixes moments' pulse at n = 150

sys.path.insert(0, str(REPO_ROOT / "ghost_ld"))
import ghost_models as gm                                   # noqa: E402

GHOST_LD_FITS = REPO_ROOT / "ghost_ld" / "results" / "ZI" / "sexavg" / "dropbin0"
FITS = {   # name here -> (ghost_ld fit folder, model function)
    "nate_1pulse": ("fit_ghost_pulse_nate_full", gm.ghost_pulse_nate),
    "nate_2pulse": ("fit_ghost_2pulse_nate_full", gm.ghost_2pulse_nate),
}
LABELS = {"nate_1pulse": "Nate's 1 pulse", "nate_2pulse": "Nate's 2 pulses"}
COLORS = {"nate_1pulse": ORANGE, "nate_2pulse": BLUE}
OUT_DIR = RESULTS_DIR / "nate_pulse_models" / "cross_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: Data and fits
sfs = load_sfs()

result, expected = {}, {}
for name, (folder, fn) in FITS.items():
    fit = pickle.load(open(GHOST_LD_FITS / folder / "best_fit.pkl", "rb"))
    params = fit["best_params"][0]
    param_names = ["N_ANC"] + [p for p in params if p != "N_ANC"]     # N_ANC first: theta scaling

    # Step 2: Expected SFS and numbers
    def model(p, cfg=None, fn=fn):
        return fn(p, sampled="ZI")
    log10_vec = np.log10([params[p] for p in param_names])
    exp = np.asarray(_diffusion_sfs(log10_vec, model, param_names, ["ZI"], [sfs["n"]], sfs["cfg"]).data, dtype=float)
    expected[name] = exp
    result[name] = {"ghost_ld_fit": str(GHOST_LD_FITS / folder / "best_fit.pkl"), "params": params,
                    "ld_logL": float(fit["best_ll"][0]), "expected_sfs": exp, **summarize(exp, sfs)}
    r = result[name]
    print(f"\n{LABELS[name]}: " + ", ".join(f"{k} = {v:.3g}" if v < 1 else f"{k} = {v:,.0f}" for k, v in params.items()))
    print(f"  on the LD : logL {r['ld_logL']:,.1f}")
    print(f"  on the SFS: logL {r['sfs_logL']:,.1f}, SNPs x{r['snp_ratio_model_over_data']:.2f} the data, "
          f"singletons {r['singleton_fraction_model']:.1%} (data {r['singleton_fraction_data']:.1%})")
    plot_sfs_lines(sfs["obs"], {"LD best fit": exp},
                   title=f"{LABELS[name]}: SFS predicted by the LD fit vs. ZI SFS",
                   out_png=OUT_DIR / f"sfs_from_ld_fit_{name}.png", colors=[ORANGE])

# Step 3: Save, and both together
save_fit(result, OUT_DIR / "cross_check.pkl")
plot_sfs_lines(sfs["obs"], {LABELS[k]: expected[k] for k in FITS},
               title="ZI SFS vs. the SFS predicted by Nate's pulse LD fits",
               out_png=OUT_DIR / "sfs_from_ld_fits.png", colors=[COLORS[k] for k in FITS])
