##############################################################################
# Parametric bootstrap rules (used by calibration_bootstrap.smk).
#
# Deliberately does NOT include rules/real_data_rules.smk: with no rule here
# able to produce the calibration replicates or the real fits, this workflow
# can never re-run them -- it only reads them. The handful of real-data
# settings it needs are rebuilt below from the same sources real_data_rules
# uses (src/real_paths.py + the experiment config), so the bootstrap fits
# mirror the real ones exactly:
#
#   real data (real_data_rules.smk)          bootstrap replicate (this file)
#   ---------------------------------        -----------------------------------
#   infer_engine_real (moments, dadi)        boot_infer_sfs
#   aggregate_opts_engine_real               boot_aggregate
#   real_vcf_windows + compute_ld_real       boot_ld_stats  (one job per replicate)
#   aggregate_ld_windows_real                boot_ld_means
#   infer_momentsld_real                     boot_infer_momentsld
#   aggregate_opts_momentsld_real            boot_aggregate
#   build_real_prediction_dataset            boot_build_features
#   predict_real_data                        boot_predict
#   --                                       boot_summarize (100-row tables + CIs)
##############################################################################
from src.real_paths import real_paths

RP = real_paths(CFG, CFG["demographic_model"])
REAL_FIT_ROOT  = RP["REAL_FIT_ROOT"]
REAL_LD_ENGINE = RP["REAL_LD_ENGINE"]          # e.g. MomentsLD_Chr2R_100kb

REAL_DATA_CFG = CFG.get("real_data_analysis", {})
REAL_ARMS     = REAL_DATA_CFG.get("arms", ["Chr3L"])
if len(REAL_ARMS) != 1:
    # Calibration replicates simulate one region (the config's recombination
    # map), so they only stand in for a single-arm real fit.
    raise ValueError(f"calibration_bootstrap needs exactly one real_data_analysis.arms entry, got {REAL_ARMS}")
REAL_ARM = REAL_ARMS[0]

# The observed SFS meta of the real fit: its sequence_length is what
# infer_engine_real passed as --real-sequence-length.
REAL_SFS_META = f"{RP['DROSO_DIR']}/{REAL_ARM}/unfolded{RP['SFS_SUFFIX']}.sfs.meta.json"

# Real LD windowing (real_vcf_windows): window size, count ("auto" = span // size).
REAL_WINDOW_BP = int(REAL_DATA_CFG.get("window_size_bp", 10_000_000))
_raw_nw = REAL_DATA_CFG.get("num_windows", 100)
REAL_NUM_WINDOWS_MODE = "auto" if str(_raw_nw).lower() == "auto" else int(_raw_nw)

MODEL_PY = (
    f"demes_models:{MODEL}_model"
    if MODEL != "drosophila_three_epoch"
    else "demes_models:drosophila_three_epoch"
)

# Same rule as real_data_rules: MomentsLD only reads an SFS fit to anchor
# N_ref (scaled units) or to pin a "moments_best" fixed parameter. Here that
# fit is the replicate's OWN moments fit, never the real one.
USE_SCALED_UNITS = bool(CFG.get("momentsld_use_scaled_units", True))
MOMENTSLD_NEEDS_SFS_FIT = USE_SCALED_UNITS or any(
    v == "moments_best" for v in CFG.get("fixed_parameters", {}).values()
)

# ── Bootstrap settings ──────────────────────────────────────────────────────
BOOT_VARIANT   = config.get("boot_variant", "wo_FIM_wo_SFSresids")
BOOT_MODEL_KEY = config.get("boot_model_key", "xgboost")
BOOT_RESTARTS  = int(config.get("boot_restarts", NUM_OPTIMS))
BOOT_TOP_K     = int(CFG.get("real_top_k", TOP_K))   # rep_0..rep_{K-1} the model expects
if not BOOT_TOP_K <= BOOT_RESTARTS <= NUM_OPTIMS:
    raise ValueError(f"boot_restarts must be in [{BOOT_TOP_K}, {NUM_OPTIMS}] "
                     f"(top_k .. num_optimizations), got {BOOT_RESTARTS}")
# Restart indices index rows of the SAME num_optimizations-row LHS grid
# (inference_utils.lhs_start_log10), so runs 0..N-1 are identical whatever N is.
BOOT_OPTS = list(range(BOOT_RESTARTS))
# Optional: bootstrap only the first boot_n_reps replicates (default: all).
_N_CALIB_REPS = int(CFG.get("calibration_n_replicates", 20))
BOOT_N_REPS = int(config.get("boot_n_reps", _N_CALIB_REPS))
if not 1 <= BOOT_N_REPS <= _N_CALIB_REPS:
    raise ValueError(f"boot_n_reps must be in [1, {_N_CALIB_REPS}], got {BOOT_N_REPS}")
BOOT_REPS = list(range(BOOT_N_REPS))

# Inputs (read-only): the calibration replicates real_data.smk simulated.
# MODELING_SUFFIX: "_maxr<value>" with ld_max_r set (same folders run_calibration.sh uses).
CALIB_DIR = f"{REAL_FIT_ROOT}/calibration_{{variant}}{MODELING_SUFFIX}/{{model_key}}"
CALIB_REP = f"{CALIB_DIR}/replicate_{{rep}}"
# Outputs.
BOOT_DIR = f"{CALIB_DIR}/bootstrap"
BOOT_REP = f"{BOOT_DIR}/replicate_{{rep}}"
# Per-restart runs (runs/run_<opt>/) and LD stats (ld/) don't depend on how
# many restarts are run, so they're shared; everything downstream of the top-K
# pick does, so it gets its own restarts_<N>/ folder -- a later run with more
# restarts reuses runs 0..N-1 and never overwrites this run's results.
BOOT_TAG = f"restarts_{BOOT_RESTARTS}"
BOOT_AGG = f"{BOOT_REP}/{BOOT_TAG}"          # per replicate: inferences/, prediction/
# Summary tables depend on which replicates are included -> own folder when
# only a subset is bootstrapped (restarts_100_reps50/ etc.).
BOOT_OUT = f"{BOOT_DIR}/{BOOT_TAG}" + ("" if BOOT_N_REPS == _N_CALIB_REPS else f"_reps{BOOT_N_REPS}")

SFS_ENGINES = ["moments", "dadi"]
ALL_ENGINES = SFS_ENGINES + [REAL_LD_ENGINE]

def _modeling_dir(variant):
    return real_side_modeling_dir(variant)

wildcard_constraints:
    rep        = r"\d+",
    model_key  = "|".join(MODEL_KEYS),
    boot_engine = "|".join(ALL_ENGINES),
    sfs_engine  = "|".join(SFS_ENGINES),


##############################################################################
# SFS: moments / dadi, one restart per job (mirrors infer_engine_real)
##############################################################################
rule boot_infer_sfs:
    input:
        sfs  = ancient(f"{CALIB_REP}/SFS.pkl"),
        meta = REAL_SFS_META,
    output:
        pkl = f"{BOOT_REP}/runs/run_{{opt}}/inferences/{{sfs_engine}}/best_fit.pkl",
    params:
        outdir = lambda w: f"{BOOT_REP}/runs/run_{{opt}}/inferences".format(**dict(w.items())),
        cfg    = EXP_CFG,
        model_py = MODEL_PY,
    threads: 2
    shell:
        r"""
        set -euo pipefail
        seq_len=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['sequence_length'])" "{input.meta}")
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/moments_dadi_inference_real.py \
          --mode {wildcards.sfs_engine} \
          --sfs-file "{input.sfs}" \
          --config "{params.cfg}" \
          --model-py "{params.model_py}" \
          --outdir "{params.outdir}" \
          --opt-seed {wildcards.opt} \
          --real-sequence-length "$seq_len" \
          -v
        """


##############################################################################
# LD: tree sequence -> pseudo-diploid VCF -> windows -> per-window LD stats.
# Same pairing / region genetic map as the simulation pipeline
# (src.windowing.materialize_full_vcf) and the same window size/count rule as
# real_vcf_windows. One job per replicate (rather than a checkpoint + one job
# per window) to keep the DAG small; within the job the windows run in
# parallel on the job's threads (boot_ld_threads, default 8).
# compute_ld_window.py skips windows it already wrote, so a rerun resumes
# where it stopped (unreadable leftovers from a killed run are deleted first).
##############################################################################
BOOT_LD_THREADS = int(config.get("boot_ld_threads", 8))

rule boot_ld_stats:
    input:
        trees = ancient(f"{CALIB_REP}/tree_sequence.trees"),
    output:
        done = f"{BOOT_REP}/ld/LD_stats/.done",
    params:
        ld_dir = lambda w: f"{BOOT_REP}/ld".format(**dict(w.items())),
        cfg    = EXP_CFG,
        bins   = R_BINS_STR,
    threads: BOOT_LD_THREADS
    run:
        import pickle, subprocess
        from concurrent.futures import ThreadPoolExecutor
        from src.windowing import materialize_full_vcf, window_vcf, _vcf_bounds

        ld_dir = Path(params.ld_dir)
        win_dir = ld_dir / "windows"

        for pkl in (ld_dir / "LD_stats").glob("LD_stats_window_*.pkl"):
            try:
                with open(pkl, "rb") as fh:
                    pickle.load(fh)
            except Exception:
                print(f"[boot_ld_stats] removing unreadable {pkl}")
                pkl.unlink()

        vcf_gz = materialize_full_vcf(Path(input.trees), win_dir, cfg=CFG)

        if REAL_NUM_WINDOWS_MODE == "auto":
            _, first, last = _vcf_bounds(vcf_gz)
            n = max(1, (last - first + 1) // REAL_WINDOW_BP)
        else:
            n = REAL_NUM_WINDOWS_MODE
        window_vcf(vcf_gz, win_dir, window_size=REAL_WINDOW_BP, num_windows=n,
                   recomb_rate=float(CFG["recombination_rate"]))

        n_written = len(list(win_dir.glob("window_*.vcf.gz")))
        print(f"[boot_ld_stats] replicate {wildcards.rep}: {n_written} windows of "
              f"{REAL_WINDOW_BP} bp, {threads} at a time")

        def _one(i):
            subprocess.check_call([
                "python", "snakemake_scripts/compute_ld_window.py",
                "--sim-dir", str(ld_dir), "--window-index", str(i),
                "--config-file", params.cfg, "--r-bins", params.bins,
                "--haplotypes",
            ])

        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(_one, range(n_written)))   # list() re-raises any failure

        n_stats = len(list((ld_dir / "LD_stats").glob("LD_stats_window_*.pkl")))
        if n_stats != n_written:
            raise RuntimeError(f"{n_stats} LD_stats pkls for {n_written} windows")
        Path(output.done).write_text(f"{n_written}\n")


rule boot_ld_means:
    input:
        done = rules.boot_ld_stats.output.done,
    output:
        mv = f"{BOOT_REP}/ld/means.varcovs.pkl",
    params:
        rep_dir = lambda w: BOOT_REP.format(**dict(w.items())),
        ld_dir  = lambda w: f"{BOOT_REP}/ld".format(**dict(w.items())),
        cfg     = EXP_CFG,
        bins    = R_BINS_STR,
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/LD_inference.py \
            --run-dir     "{params.rep_dir}" \
            --output-root "{params.ld_dir}" \
            --config-file "{params.cfg}" \
            --r-bins      "{params.bins}" \
            --real-data \
            --skip-optimize
        """


##############################################################################
# MomentsLD, one restart per job (mirrors infer_momentsld_real)
##############################################################################
# Same r-bin cutoff as the real fit (experiment config "ld_max_r", see
# infer_momentsld_real), so each replicate is fit exactly like the real data.
_BOOT_LD_MAX_R = CFG.get("ld_max_r")
BOOT_LD_MAX_R_FLAG = "" if _BOOT_LD_MAX_R is None else f"--max-r {float(_BOOT_LD_MAX_R)}"

def _boot_momentsld_flag(w, input):
    if not MOMENTSLD_NEEDS_SFS_FIT:
        return "--n-ref 1.0"
    flag = f'--sfs-best-fit-pkl "{input.sfs_best}"'
    return flag if USE_SCALED_UNITS else f"{flag} --n-ref 1.0"

rule boot_infer_momentsld:
    input:
        mv = rules.boot_ld_means.output.mv,
        sfs_best = lambda w: [f"{BOOT_AGG}/inferences/moments/best_fit.pkl".format(**dict(w.items()))] if MOMENTSLD_NEEDS_SFS_FIT else [],
    output:
        pkl = f"{BOOT_REP}/runs/run_{{opt}}/inferences/{REAL_LD_ENGINE}/best_fit.pkl",
    params:
        outdir    = lambda w: f"{BOOT_REP}/runs/run_{{opt}}/inferences/{REAL_LD_ENGINE}".format(**dict(w.items())),
        cfg       = EXP_CFG,
        bins      = R_BINS_STR,
        seed_flag = _boot_momentsld_flag,
    threads: 1
    shell:
        r"""
        set -euo pipefail
        mkdir -p "{params.outdir}"
        PYTHONPATH={workflow.basedir} \
        python src/MomentsLD_real_data.py \
            --config        "{params.cfg}" \
            --empirical     "{input.mv}" \
            --outdir        "{params.outdir}" \
            {params.seed_flag} \
            --r-bins        "{params.bins}" \
            {BOOT_LD_MAX_R_FLAG} \
            --normalization 0 \
            --opt-seed      {wildcards.opt} \
            --verbose
        test -f "{output.pkl}"
        """


##############################################################################
# Top-K across restarts, per engine (mirrors aggregate_opts_engine_real /
# aggregate_opts_momentsld_real)
##############################################################################
rule boot_aggregate:
    input:
        runs = lambda w: [f"{BOOT_REP}/runs/run_{o}/inferences/{w.boot_engine}/best_fit.pkl".format(**dict(w.items()))
                          for o in BOOT_OPTS],
    output:
        pkl = f"{BOOT_AGG}/inferences/{{boot_engine}}/best_fit.pkl",
    run:
        import pickle
        from src.aggregate_utils import aggregate_top_k

        records = [(p, i) for i, p in enumerate(input.runs)]
        if wildcards.boot_engine in SFS_ENGINES:
            best, diag = aggregate_top_k(records, BOOT_TOP_K,
                                         extra_fields=("theta_hat", "N_ANC_implied_from_theta"))
            best = {"mode": wildcards.boot_engine, **best}
        else:
            best, diag = aggregate_top_k(records, BOOT_TOP_K)
            best = {"mode": "momentsLD", **best}
        if len(best["best_ll"]) < BOOT_TOP_K:
            raise ValueError(f"only {len(best['best_ll'])} usable restarts for "
                             f"{wildcards.boot_engine}, need {BOOT_TOP_K}")

        Path(output.pkl).parent.mkdir(parents=True, exist_ok=True)
        with open(output.pkl, "wb") as fh:
            pickle.dump(best, fh)
        print(f"[boot] replicate {wildcards.rep}: top {BOOT_TOP_K} of "
              f"{diag['n_entries']} {wildcards.boot_engine} restarts -> {output.pkl}")


##############################################################################
# Features + prediction (mirrors build_real_prediction_dataset /
# predict_real_data). Only the without-FIM / without-residuals variant: this
# workflow does not compute FIM or SFS residuals for the replicates.
##############################################################################
rule boot_build_features:
    input:
        cfg   = EXP_CFG,
        fits  = lambda w: [f"{BOOT_AGG}/inferences/{e}/best_fit.pkl".format(**dict(w.items())) for e in ALL_ENGINES],
        train_features       = lambda w: f"{_modeling_dir(w.variant)}/datasets/features_df.pkl",
        empirical_norm_stats = lambda w: f"{_modeling_dir(w.variant)}/datasets/empirical_norm_stats.json",
    output:
        feats = f"{BOOT_AGG}/prediction/real_features_df.pkl",
        raw   = f"{BOOT_AGG}/prediction/real_features_raw_df.pkl",
        meta  = f"{BOOT_AGG}/prediction/real_dataset_meta.json",
    wildcard_constraints:
        variant = "wo_FIM_wo_SFSresids",
    params:
        inf_dir = lambda w: f"{BOOT_AGG}/inferences".format(**dict(w.items())),
        out_dir = lambda w: f"{BOOT_AGG}/prediction".format(**dict(w.items())),
        ld_engine = REAL_LD_ENGINE,
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/build_real_prediction_dataset.py \
            --config               "{input.cfg}" \
            --real-inf-dir         "{params.inf_dir}" \
            --ld-engine-subdir     "{params.ld_engine}" \
            --train-features       "{input.train_features}" \
            --empirical-norm-stats "{input.empirical_norm_stats}" \
            --out-dir              "{params.out_dir}" \
            --allow-missing
        """


rule boot_predict:
    input:
        feats          = rules.boot_build_features.output.feats,
        model          = lambda w: real_side_model_obj(w.variant, w.model_key),
        train_features = lambda w: f"{_modeling_dir(w.variant)}/datasets/features_df.pkl",
        cfg            = EXP_CFG,
    output:
        json = f"{BOOT_AGG}/prediction/predictions_{{model_key}}.json",
    params:
        out_prefix = lambda w: f"{BOOT_AGG}/prediction/predictions_{{model_key}}".format(**dict(w.items())),
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/predict_real_data.py \
            --model-obj      "{input.model}" \
            --real-features  "{input.feats}" \
            --train-features "{input.train_features}" \
            --config         "{input.cfg}" \
            --out-prefix     "{params.out_prefix}" \
            --model-key      "{wildcards.model_key}"
        """


##############################################################################
# One row per replicate: features (raw + normalized) and predictions, plus
# bootstrap bias / SE / intervals against the simulated-at parameters.
##############################################################################
rule boot_summarize:
    input:
        truth = ancient(f"{CALIB_DIR}/fitted_params.json"),
        train_features = lambda w: f"{_modeling_dir(w.variant)}/datasets/features_df.pkl",
        feats = lambda w: [f"{BOOT_DIR}/replicate_{r}/{BOOT_TAG}/prediction/real_features_df.pkl".format(**dict(w.items())) for r in BOOT_REPS],
        raw   = lambda w: [f"{BOOT_DIR}/replicate_{r}/{BOOT_TAG}/prediction/real_features_raw_df.pkl".format(**dict(w.items())) for r in BOOT_REPS],
        preds = lambda w: [f"{BOOT_DIR}/replicate_{r}/{BOOT_TAG}/prediction/predictions_{w.model_key}.json".format(**dict(w.items())) for r in BOOT_REPS],
    output:
        features     = f"{BOOT_OUT}/features_df.pkl",
        features_raw = f"{BOOT_OUT}/features_raw_df.pkl",
        predictions  = f"{BOOT_OUT}/predictions.csv",
        summary      = f"{BOOT_OUT}/bootstrap_summary.json",
    params:
        reps = BOOT_REPS,
        restarts = BOOT_RESTARTS,
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/summarize_calibration_bootstrap.py \
            --truth          "{input.truth}" \
            --train-features "{input.train_features}" \
            --features       {input.feats} \
            --features-raw   {input.raw} \
            --predictions    {input.preds} \
            --rep-ids        {params.reps} \
            --restarts       {params.restarts} \
            --out-features     "{output.features}" \
            --out-features-raw "{output.features_raw}" \
            --out-predictions  "{output.predictions}" \
            --out-summary      "{output.summary}"
        """


# Histogram per parameter of the bootstrap predictions (src.plotting_helpers).
_MODEL_LABELS = {"xgboost": "XGBoost", "random_forest": "random forest"}

rule boot_plot_histograms:
    input:
        predictions = f"{BOOT_OUT}/predictions.csv",
        summary     = f"{BOOT_OUT}/bootstrap_summary.json",
    output:
        png = f"{BOOT_OUT}/bootstrap_histograms.png",
    params:
        label = lambda w: _MODEL_LABELS.get(w.model_key, w.model_key),
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/plot_bootstrap_histograms.py \
            --predictions "{input.predictions}" \
            --summary     "{input.summary}" \
            --out         "{output.png}" \
            --model-label "{params.label}"
        """
