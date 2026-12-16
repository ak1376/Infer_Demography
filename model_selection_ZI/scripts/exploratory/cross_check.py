# Cross-check: test each fit on the other kind of data
'''
Each model has two fits:
    LD fit   momentsLD on the ZI LD curves   (results/<model>/ld_fit/fit.pkl)
    SFS fit  moments on the ZI SFS           (results/<model>/sfs_fit/fit.pkl)

Here each fit is tested on the data it was NOT fit to:
    sfs_from_ld_fit.png   the SFS the LD fit predicts, vs. the ZI SFS (and the SFS fit)
    ld_from_sfs_fit.png   the LD curves the SFS fit predicts, vs. the ZI LD (and the LD fit)

If both fits agree, the model explains the LD and the SFS with the same history.
If they don't, the two kinds of data want different histories from this model.

A model without an SFS fit yet gets only the LD fit's checks.

Run it for every model, or only for some (their files only; the comparison plots in
results/comparisons/ are remade only when every model is run):
    python cross_check.py                                # all models
    python cross_check.py ghost_pulse_mig_size_change    # only this one

These will be the steps:
    1. Load the ZI LD and SFS, and both fits of each model.
    2. For each model: score each fit on both kinds of data, save the numbers to
       results/<model>/cross_check/cross_check.pkl and make the two plots.
    3. Plots with both models together in results/comparisons/.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import sys

import ld_data
from ld_data import RESULTS_DIR, COMPARISONS_DIR, fit_dir, load_fit, save_fit
from models import MODELS
from plotting import plot_sfs_lines, plot_curves_vs_data, ORANGE, BLUE
from sfs_data import load_sfs, expected_sfs, summarize

LABELS = {"ghost_pulse_mig_size_change": "ghost pulse + migration + size change",
          "ghost_migration": "ghost migration", "size_change": "size change", "constant_size": "constant size"}
ORDER = ["ghost_migration", "size_change", "constant_size"]          # the comparison plots
EXTRA = ["ghost_pulse_mig_size_change"]                              # checked only when named
TO_CHECK = sys.argv[1:] or ORDER
unknown = set(TO_CHECK) - set(ORDER) - set(EXTRA)
if unknown:
    sys.exit(f"unknown model(s): {', '.join(sorted(unknown))}; choose from {', '.join(ORDER + EXTRA)}")
COLORS = {"ghost_migration": BLUE, "size_change": ORANGE, "constant_size": "#8a8a8a"}   # comparison plots
LD_FIT_COLOR, SFS_FIT_COLOR = ORANGE, BLUE

# Step 1: Data and fits
ld = ld_data.load_ld_data()
sfs = load_sfs()

fits = {}
for name in TO_CHECK:
    fits[name] = {"ld_fit": load_fit(RESULTS_DIR / name / "ld_fit" / "fit.pkl")["best_params"]}
    sfs_fit_pkl = RESULTS_DIR / name / "sfs_fit" / "fit.pkl"
    if sfs_fit_pkl.exists():
        fits[name]["sfs_fit"] = load_fit(sfs_fit_pkl)["best_params"]
    else:
        print(f"{name}: no SFS fit yet, so only the LD fit is checked")


def fmt(params: dict) -> str:
    return ", ".join(f"{k} = {v:.2%}" if k == "p_misid" else f"{k} = {v:.3g}" if v < 1 else f"{k} = {v:,.0f}"
                     for k, v in params.items())


# Step 2: Each model
sfs_of, ld_of = {}, {}           # kept for the comparison plots
for name in TO_CHECK:
    model, _ = MODELS[name]
    out_dir = fit_dir(name, "cross_check")
    result = {"model": name}
    sfs_of[name], ld_of[name] = {}, {}

    for kind in fits[name]:
        params = fits[name][kind]
        # The SFS fit's p_misid is used for its SFS; LD has no ancestral alleles, so
        # LD uses only the demographic parameters. The LD fit has no p_misid (none assumed).
        demog = {p: v for p, v in params.items() if p != "p_misid"}
        exp_sfs = expected_sfs(name, params, sfs)
        curves = ld_data.ld_curve(model, demog, ld["r_bins"])
        ld_logL = ld_data.score(model, demog, ld["mv"], ld["r_bins"])[0]
        sfs_of[name][kind], ld_of[name][kind] = exp_sfs, curves
        result[kind] = {"params": params, "ld_logL": float(ld_logL), "ld_curves": curves,
                        "expected_sfs": exp_sfs, **summarize(exp_sfs, sfs)}

    save_fit(result, out_dir / "cross_check.pkl")

    print(f"\n{name}")
    for kind, label in (("ld_fit", "LD fit "), ("sfs_fit", "SFS fit")):
        if kind not in result:
            continue
        r = result[kind]
        print(f"  {label}: {fmt(r['params'])}")
        print(f"    on the LD : logL {r['ld_logL']:,.1f}")
        print(f"    on the SFS: logL {r['sfs_logL']:,.1f}, SNPs x{r['snp_ratio_model_over_data']:.2f} the data, "
              f"singletons {r['singleton_fraction_model']:.1%} (data {r['singleton_fraction_data']:.1%})")

    lines = {"LD best fit": sfs_of[name]["ld_fit"]}
    if "sfs_fit" in fits[name]:
        lines["SFS best fit"] = sfs_of[name]["sfs_fit"]
    plot_sfs_lines(
        sfs["obs"], lines,
        title=f"{LABELS[name]}: SFS predicted by the LD fit vs. ZI SFS",
        out_png=out_dir / "sfs_from_ld_fit.png", colors=[LD_FIT_COLOR, SFS_FIT_COLOR][:len(lines)],
    )
    if "sfs_fit" not in fits[name]:
        continue
    plot_curves_vs_data(
        r_mids=ld["r_mids"], emp=ld["emp"], emp_se=ld["emp_se"],
        curves={
            f"SFS best fit ({fmt(fits[name]['sfs_fit'])}), LD logL = {result['sfs_fit']['ld_logL']:,.1f}":
                ld_of[name]["sfs_fit"],
            f"LD best fit ({fmt(fits[name]['ld_fit'])}), LD logL = {result['ld_fit']['ld_logL']:,.1f}":
                ld_of[name]["ld_fit"],
        },
        title=f"{LABELS[name]}: LD predicted by the SFS fit vs. ZI LD",
        out_png=out_dir / "ld_from_sfs_fit.png", colors=[SFS_FIT_COLOR, LD_FIT_COLOR],
    )

# Step 3: All models together (only when every model was run)
if sys.argv[1:]:
    sys.exit(0)
plot_sfs_lines(
    sfs["obs"], {LABELS[k]: sfs_of[k]["ld_fit"] for k in ORDER},
    title="ZI SFS vs. the SFS predicted by the momentsLD best fits",
    out_png=COMPARISONS_DIR / "sfs_from_ld_fits.png", colors=[COLORS[k] for k in ORDER],
)
WITH_SFS_FIT = [k for k in ORDER if "sfs_fit" in fits[k]]
plot_curves_vs_data(
    r_mids=ld["r_mids"], emp=ld["emp"], emp_se=ld["emp_se"],
    curves={LABELS[k]: ld_of[k]["sfs_fit"] for k in WITH_SFS_FIT},
    title="ZI LD vs. the LD predicted by the moments best fits to the SFS",
    out_png=COMPARISONS_DIR / "ld_from_sfs_fits.png", colors=[COLORS[k] for k in WITH_SFS_FIT],
)
