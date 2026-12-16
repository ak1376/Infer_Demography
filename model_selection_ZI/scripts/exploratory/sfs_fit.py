# moments fits of the ZI models to the SFS
'''
Fit each model to the ZI site frequency spectrum (SFS) with moments. This is the SFS
counterpart of the momentsLD fits in constant_size_test.py and size_change_test.py.

Every model gets one extra parameter, p_misid: the fraction of SNPs whose ancestral
allele was guessed wrong (they show up flipped, at the right end of the SFS). The
pipeline's fit_model can't fit p_misid, so fit_sfs in sfs_data.py is used: the same
optimizer recipe, plus moments' flip_ancestral_misid.

These will be the steps:
    1. Load the ZI SFS (Chr2R, all 173 flies, projected to 150 chromosomes; sfs_data.py).
    2. For each model: moments optimization from several random starts, keep the best.
    3. Save each fit to results/<model>/sfs_fit/fit.pkl and plot it against the data.
    4. Plot all models' SFS fits together in results/comparisons/.

Run it for every model, or only for some, leaving the other fits as they are:
    python sfs_fit.py                     # all models
    python sfs_fit.py ghost_migration     # only this one
Each model's random starts are the same either way.

--n 40: fit the SFS projected further down to 40 chromosomes (much faster for pulse
models). Saved to results/<model>/sfs_fit_proj40/ and comparisons/sfs_fits_proj40.png,
so the 150-chromosome fits stay as they are. logLs at different n can't be compared.
    python sfs_fit.py --n 40 constant_size size_change two_pulse

Testing each fit on the other kind of data (LD fit on the SFS, SFS fit on the LD)
is done in cross_check.py.
'''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # shared code (ld_data, models, ...) is in scripts/
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")     # one thread per run; runs go in parallel

import numpy as np

from ld_data import fit_dir, save_fit, load_fit, random_start, RESULTS_DIR, COMPARISONS_DIR
from models import MODELS
from plotting import plot_sfs_lines, ORANGE, BLUE
from sfs_data import load_sfs, expected_sfs, fit_sfs, summarize, MUTATION_RATE, PROJECTION, SFS_PKL

# Search ranges: the same as the momentsLD fits use
# (constant_size_test.py, size_change_test.py and ghost_migration_test.py).
# p_misid: fraction of SNPs with the wrong ancestral allele, from 0.01% to 20%.
P_MISID_BOUNDS = (1e-4, 0.2)
BOUNDS = {
    "constant_size": {"N_ANC": (3162, 3_000_000),
                      "p_misid": P_MISID_BOUNDS},
    "size_change": {"N_ANC": (100, 3_000_000),
                    "N_recent": (3162, 3_000_000),
                    "T_change": (10, 1_000_000),
                    "p_misid": P_MISID_BOUNDS},
    "ghost_migration": {"N_ANC": (100, 3_000_000),
                        "N_ghost": (100, 3_000_000),
                        "T_split": (100, 10_000_000),
                        "m": (1e-8, 1e-4),
                        "p_misid": P_MISID_BOUNDS},
    # Nate's two-pulse model: the same ranges as his LD fit in ghost_ld
    "two_pulse": {"N_ANC": (1_000, 10_000_000),
                  "N_ZI": (1_000, 10_000_000),
                  "N_ghost": (10_000, 100_000_000),
                  "T_split": (100, 1_000_000),
                  "u": (0.001, 0.999),
                  "f": (1e-4, 0.95),
                  "f2": (1e-4, 0.95),
                  "v": (0.001, 0.999),
                  "p_misid": P_MISID_BOUNDS},
    # pulse + migration + size change: the same ranges as its LD fit (ghost_pulse_mig_size_change_test.py)
    "ghost_pulse_mig_size_change": {"N_ANC": (100, 3_000_000),
                                    "N_recent": (100, 3_000_000),
                                    "T_change": (10, 1_000_000),
                                    "N_ghost": (100, 3_000_000),
                                    "T_split": (100, 10_000_000),
                                    "u": (0.001, 0.999),
                                    "f": (1e-4, 0.95),
                                    "m": (1e-8, 1e-4),
                                    "p_misid": P_MISID_BOUNDS},
}
N_RESTARTS = 20                      # random starts per model; one moments run takes seconds
N_RESTARTS_OF = {"two_pulse": 50, "ghost_pulse_mig_size_change": 50}    # more for models with many parameters (the best fit is rare)
OPT_ALGORITHM = "LD_LBFGS"           # as in the ZI configs
OPT_MAXEVAL = 300
N_WORKERS = 20                       # runs at the same time (cores)
N_WORKERS_OF = {"two_pulse": 50, "ghost_pulse_mig_size_change": 50}   # all at once: slow models, one round
RUN_TIME_LIMIT = 45 * 60             # seconds; a run still going after this is stopped and skipped
                                     # (extreme parameters, e.g. tiny ZI + huge old ghost, make moments crawl;
                                     # pulse models are slow too)

LABELS = {"size_change": "size change", "constant_size": "constant size", "ghost_migration": "ghost migration",
          "two_pulse": "two pulses (Nate)", "ghost_pulse_mig_size_change": "pulse + migration + size change"}
ORDER = ["size_change", "constant_size", "ghost_migration", "two_pulse", "ghost_pulse_mig_size_change"]   # new models go last: older keep their starts
COLORS = {"ghost_migration": BLUE, "size_change": ORANGE, "constant_size": "#8a8a8a", "two_pulse": "#8e44ad",
          "ghost_pulse_mig_size_change": "#d35400"}

args = sys.argv[1:]
N_CHROM = PROJECTION                                  # 150
if "--n" in args:
    i = args.index("--n")
    N_CHROM = int(args[i + 1])
    del args[i:i + 2]
KIND = "sfs_fit" if N_CHROM == PROJECTION else f"sfs_fit_proj{N_CHROM}"   # results/<model>/<KIND>/
COMPARISON_PNG = COMPARISONS_DIR / ("sfs_fits.png" if N_CHROM == PROJECTION else f"sfs_fits_proj{N_CHROM}.png")
LABEL_X = 100 if N_CHROM >= 150 else int(0.4 * N_CHROM)   # where the plot labels its lines
TO_FIT = args or ORDER
unknown = set(TO_FIT) - set(ORDER)
if unknown:
    sys.exit(f"unknown model(s): {', '.join(sorted(unknown))}; choose from {', '.join(ORDER)}")

# Step 1: Load the ZI SFS
data = load_sfs(N_CHROM)

def fmt(params: dict) -> str:
    return ", ".join(f"{k} = {v:.2%}" if k == "p_misid" else f"{k} = {v:.3g}" if v < 1 else f"{k} = {v:,.0f}"
                     for k, v in params.items())


def _one_run(name, start, bounds, queue):
    params, ll = fit_sfs(name, start, bounds, data, algorithm=OPT_ALGORITHM, maxeval=OPT_MAXEVAL)
    queue.put((params, ll))


def run_all(name: str, starts: list, bounds: dict, n_workers: int = N_WORKERS) -> list:
    """All starts, N_WORKERS at a time; a run past RUN_TIME_LIMIT is stopped and left out."""
    ctx = mp.get_context("fork")
    todo, running, runs = list(enumerate(starts)), {}, []
    while todo or running:
        while todo and len(running) < n_workers:
            i, start = todo.pop(0)
            q = ctx.Queue()
            proc = ctx.Process(target=_one_run, args=(name, start, bounds, q))
            proc.start()
            running[i] = (proc, q, time.time())
        for i, (proc, q, t0) in list(running.items()):
            if not q.empty():
                params, ll = q.get()
                proc.join()
                runs.append({"run": i, "start": starts[i], "params": params, "logL": ll,
                             "seconds": time.time() - t0})
                print(f"  run {i:2d}: logL = {ll:,.1f}  {fmt(params)}   ({time.time() - t0:,.0f} s)", flush=True)
                del running[i]
            elif not proc.is_alive():
                print(f"  run {i:2d}: crashed (exit code {proc.exitcode}), left out", flush=True)
                del running[i]
            elif time.time() - t0 > RUN_TIME_LIMIT:
                proc.terminate(); proc.join()
                print(f"  run {i:2d}: stopped after {RUN_TIME_LIMIT / 60:.0f} min, left out   start: {fmt(starts[i])}",
                      flush=True)
                del running[i]
        time.sleep(1)
    return sorted(runs, key=lambda r: r["run"])


# Step 2: Fit each model (full Poisson log-likelihood, log(data!) included)
# The starts of every model are drawn in ORDER from one seed, fitted or not,
# so each model gets the same starts whether it is fit alone or with the others.
rng = np.random.default_rng(42)
starts_of = {name: [random_start(BOUNDS[name], rng) for _ in range(N_RESTARTS_OF.get(name, N_RESTARTS))]
             for name in ORDER}
expected = {}
for name in ORDER:
    if name not in TO_FIT:
        continue
    bounds = BOUNDS[name]
    param_names = list(bounds)                  # the model's parameters, then p_misid

    n_restarts, n_workers = len(starts_of[name]), N_WORKERS_OF.get(name, N_WORKERS)
    print(f"\nmoments fit of {name}: {n_restarts} random starts, {n_workers} at a time", flush=True)
    runs = run_all(name, starts_of[name], bounds, n_workers)

    best_run = max((r for r in runs if np.isfinite(r["logL"])), key=lambda r: r["logL"])   # nan = moments failed
    best = best_run["params"]
    # Parameters that ended at the edge of their search range (the range may be too narrow).
    at_bound = [p for p in param_names
                if min(abs(np.log10(best[p]) - np.log10(b)) for b in bounds[p]) < 1e-3]
    exp = expected_sfs(name, best, data)
    expected[name] = exp
    stats = summarize(exp, data)

    # Step 3: Save and plot this model's fit
    out_dir = fit_dir(name, KIND)
    fit = {
        "model": name,
        "sfs": str(SFS_PKL),
        "projection": data["n"],
        "mutation_rate": MUTATION_RATE,
        "sequence_length": data["L"],
        "bounds": {p: list(bounds[p]) for p in param_names},
        "optimizer": {"algorithm": OPT_ALGORITHM, "maxeval": OPT_MAXEVAL, "n_restarts": n_restarts,
                      "run_time_limit_s": RUN_TIME_LIMIT, "n_finished": len(runs)},
        "best_run": best_run,
        "best_params": best,
        "best_logL": best_run["logL"],
        "at_bound": at_bound,
        "n_params": len(param_names),
        "expected_sfs": exp,
        **stats,
        "runs": runs,
    }
    save_fit(fit, out_dir / "fit.pkl")

    print(f"Best ({len(runs)} of {n_restarts} runs finished): " + fmt(best) + f"   logL = {best_run['logL']:,.1f}")
    print(f"  singletons {stats['singleton_fraction_model']:.1%} (data {stats['singleton_fraction_data']:.1%})")
    if at_bound:
        print(f"  at the edge of its search range: {', '.join(at_bound)}")

    plot_sfs_lines(
        data["obs"], {f"{LABELS[name]}, SFS best fit": exp},
        title=f"ZI SFS vs. the moments best fit ({LABELS[name]}, {data['n']} chromosomes)",
        out_png=out_dir / "best_fit_sfs.png", colors=[ORANGE], label_x=LABEL_X,
    )

# Step 4: All models' SFS fits together (models not refit here: their saved fits)
for name in ORDER:
    saved = RESULTS_DIR / name / KIND / "fit.pkl"
    if name not in expected and saved.exists():
        expected[name] = load_fit(saved)["expected_sfs"]
shown = [k for k in ORDER if k in expected]
plot_sfs_lines(
    data["obs"], {LABELS[k]: expected[k] for k in shown},
    title=f"ZI SFS vs. the moments best fits to the SFS ({data['n']} chromosomes)",
    out_png=COMPARISON_PNG, colors=[COLORS[k] for k in shown], label_x=LABEL_X,
)
