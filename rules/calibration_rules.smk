##############################################################################
# Model calibration (posterior-predictive checks) of real-data estimates.
# Included by real_data.smk, after rules/real_data_rules.smk (uses its paths).
#
# A "calibration set" ({cset}) is one set of real-data estimates:
#   calibration_<variant>/<model_key>   a trained model's real-data prediction
#   calibration_engine_fits/<fit>       the moments / dadi / momentsLD best fit
# under REAL_FIT_ROOT. Per set:
#
#   calibration_settings      simulation_settings.json: parameters, simulator,
#                             BGS coverage (refuses to mix with replicates made
#                             with other settings)
#   calibration_simulate      replicate_<i>/SFS.pkl (+ tree_sequence.trees when
#                             calibration_keep_trees), simulated at the estimates
#   calibration_ppc           ppc/calibration_ppc.png: real SFS vs. replicates
#   calibration_ld_ppc        ppc/calibration_ld_ppc.pdf: real LD vs. the
#                             moments-LD prediction at the estimates (analytic)
#   calibration_ld_replicate  replicate_<i>/ld/means.varcovs.pkl: LD of a
#                             replicate, cut into the real data's windows
#   calibration_ld_sim_ppc    ppc/calibration_ld_sim_ppc.png: real LD vs.
#                             the replicates' LD
#   calibration_all           all of the above for one set
#
# The parametric bootstrap of a trained model's set runs on these replicates
# (calibration_bootstrap.smk). On SLURM: bash_scripts/real_data/run_calibration.sh.
#
# Options (snakemake --config KEY=VALUE, else the experiment config's key):
#   calibration_n_replicates  replicates per set          (default 20)
#   calibration_coverage      slim only: predicted | random | <percent>
#                             (default predicted; engine fits read it from
#                             calibration_coverage_from's predictions)
#   calibration_coverage_from trained model whose predicted coverage engine
#                             fits use                     (default xgboost)
#   calibration_coverage_variant  its modeling variant (default wo_FIM_wo_SFSresids)
#   calibration_keep_trees    keep each replicate's tree sequence, needed by
#                             the LD checks and the bootstrap (default true)
#   calibration_ld_threads    LD windows computed at once per replicate (16)
##############################################################################

def _calib_opt(key, default):
    return config.get(key, CFG.get(key, default))

CALIB_N_REPS          = int(_calib_opt("calibration_n_replicates", 20))
CALIB_REPS            = list(range(CALIB_N_REPS))
CALIB_COVERAGE        = str(_calib_opt("calibration_coverage", "predicted"))
CALIB_COVERAGE_FROM   = str(_calib_opt("calibration_coverage_from", "xgboost"))
CALIB_COVERAGE_VARIANT = str(_calib_opt("calibration_coverage_variant", "wo_FIM_wo_SFSresids"))
CALIB_KEEP_TREES      = str(_calib_opt("calibration_keep_trees", True)).lower() not in ("0", "false", "no")
CALIB_LD_THREADS      = int(_calib_opt("calibration_ld_threads", 16))
CALIB_ENGINE_FITS     = ["moments", "dadi", "momentsLD"]

CDIR = f"{REAL_FIT_ROOT}/{{cset}}"
CREP = f"{CDIR}/replicate_{{rep}}"
CALIB_LD_WINDOWS = f"{REAL_FIT_ROOT}/calibration_ld_windows.json"

# The real LD the LD checks compare against: the arm's own means/varcovs when
# one arm is fit on its own ("individual"), else the pooled one.
if len(REAL_ARMS) == 1 and REAL_POOLING_MODE == "individual":
    CALIB_REAL_LD = f"{REAL_LD_ROOT}/{REAL_ARMS[0]}/means.varcovs.pkl"
else:
    CALIB_REAL_LD = f"{REAL_LD_ROOT}/means.varcovs.pkl"

# With ld_max_r set, every calibration set built from truncated MomentsLD
# results gets MODELING_SUFFIX ("_maxr<value>", rules/common.smk):
# calibration_<variant>_maxr3e-05/<model>/ and calibration_engine_fits/momentsLD_maxr3e-05/.
# moments/dadi engine-fit sets don't depend on the LD fit, so they stay untagged.
def _engine_set_name(engine):
    return f"{engine}{MODELING_SUFFIX}" if engine == "momentsLD" else engine

wildcard_constraints:
    cset = (r"calibration_(?:" + "|".join(VARIANT_FEATURE_FLAGS) + r")" + re.escape(MODELING_SUFFIX)
            + r"/(?:" + "|".join(MODEL_KEYS) + r")"
            + r"|calibration_engine_fits/(?:" + "|".join(re.escape(_engine_set_name(e)) for e in CALIB_ENGINE_FITS) + r")"),


def calib_set(source, variant="wo_FIM_wo_SFSresids"):
    """{cset} for a source name: a trained model key or an engine fit."""
    if source in CALIB_ENGINE_FITS:
        return f"calibration_engine_fits/{_engine_set_name(source)}"
    return f"calibration_{variant}{MODELING_SUFFIX}/{source}"


def _cset_parts(cset):
    """-> (source, variant or None)"""
    head, source = cset.split("/", 1)
    if head == "calibration_engine_fits":
        if MODELING_SUFFIX and source.endswith(MODELING_SUFFIX):
            source = source[: -len(MODELING_SUFFIX)]
        return source, None
    variant = head[len("calibration_"):]
    if MODELING_SUFFIX:
        variant = variant[: -len(MODELING_SUFFIX)]
    return source, variant


def _cset_estimates(w):
    source, variant = _cset_parts(w.cset)
    if variant is not None:
        return f"{REAL_FIT_ROOT}/prediction_{variant}{MODELING_SUFFIX}/predictions_{source}.json"
    if source == "momentsLD":
        return REAL_LD_FIT                     # see real_data_rules.smk
    return f"{REAL_INF_ROOT}/{source}/best_fit.pkl"


def _cset_coverage_predictions(w):
    source, variant = _cset_parts(w.cset)
    if CFG.get("engine") != "slim" or CALIB_COVERAGE != "predicted" or variant is not None:
        return []
    return [f"{REAL_FIT_ROOT}/prediction_{CALIB_COVERAGE_VARIANT}{MODELING_SUFFIX}/predictions_{CALIB_COVERAGE_FROM}.json"]


def _cset_reps(w, path):
    return [path.format(cset=w.cset, rep=r) for r in CALIB_REPS]


##############################################################################
# Settings: what the replicates are simulated from. Re-runs when the estimates
# change; the guard in calibration_settings.py then stops instead of mixing
# new replicates with old ones.
##############################################################################
rule calibration_settings:
    input:
        cfg      = ancient(EXP_CFG),
        estimates = ancient(_cset_estimates),
        coverage = _cset_coverage_predictions,
    output:
        settings = f"{CDIR}/simulation_settings.json",
    params:
        source  = lambda w: _cset_parts(w.cset)[0],
        variant_arg = lambda w: f'--variant "{_cset_parts(w.cset)[1]}"' if _cset_parts(w.cset)[1] else "",
        cov_arg = lambda w, input: f'--coverage-predictions "{input.coverage[0]}"' if input.coverage else "",
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_settings.py \
            --config      "{input.cfg}" \
            --estimates   "{input.estimates}" \
            --source      "{params.source}" \
            {params.variant_arg} \
            --coverage    "{CALIB_COVERAGE}" {params.cov_arg} \
            --observed-sfs "{COMBINED_SFS}" \
            --out         "{output.settings}"
        """


##############################################################################
# One replicate. The settings and the config are ancient(): editing either
# never silently re-simulates finished replicates (the settings guard catches
# changed estimates instead). Tree sequences are not a declared output, so a
# set simulated without them is never re-simulated just to get them; the LD
# rules check for them and say so.
##############################################################################
rule calibration_simulate:
    input:
        cfg      = ancient(EXP_CFG),
        settings = ancient(f"{CDIR}/simulation_settings.json"),
    output:
        sfs  = f"{CREP}/SFS.pkl",
        meta = f"{CREP}/meta.json",
    params:
        out_dir = lambda w: CDIR.format(cset=w.cset),
        trees   = "" if CALIB_KEEP_TREES else "--no-trees",
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PARAMS=$(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["parameters"]))' "{input.settings}")
        COV=$(python -c 'import json,sys; c=json.load(open(sys.argv[1]))["coverage_percent"]; print("" if c in (None, "random") else c)' "{input.settings}")
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_simulate.py \
            --config                "{input.cfg}" \
            --params                "$PARAMS" \
            --out-dir               "{params.out_dir}" \
            --n-replicates          1 \
            --start-replicate-index {wildcards.rep} \
            {params.trees} ${{COV:+--coverage-percent "$COV"}}
        """


##############################################################################
# SFS check: pi / Tajima's D / FST / SFS shape, real vs. replicates.
##############################################################################
rule calibration_ppc:
    input:
        cfg  = ancient(EXP_CFG),
        sfs  = ancient(COMBINED_SFS),
        meta = ancient(COMBINED_SFS_META),
        reps = lambda w: _cset_reps(w, f"{CREP}/SFS.pkl"),
    output:
        png     = f"{CDIR}/ppc/calibration_ppc.png",
        summary = f"{CDIR}/ppc/calibration_ppc_summary.json",
    params:
        calibration_dir = lambda w: CDIR.format(cset=w.cset),
        title = lambda w: f"{MODEL} {_cset_parts(w.cset)[0]} ({_cset_parts(w.cset)[1] or 'best fit'}), "
                          f"simulated with {CFG.get('engine')}",
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_ppc.py \
            --config             "{input.cfg}" \
            --calibration-dir    "{params.calibration_dir}" \
            --combined-sfs       "{input.sfs}" \
            --combined-sfs-meta  "{input.meta}" \
            --out-dir            "$(dirname "{output.png}")" \
            --title              "{params.title}"
        """


##############################################################################
# LD check, analytic: real LD decay vs. the moments-LD prediction at the
# estimates. Needs no replicates.
##############################################################################
rule calibration_ld_ppc:
    input:
        cfg      = ancient(EXP_CFG),
        real_ld  = ancient(CALIB_REAL_LD),
        settings = ancient(f"{CDIR}/simulation_settings.json"),
    output:
        pdf = f"{CDIR}/ppc/calibration_ld_ppc.pdf",
    params:
        title = lambda w: f"LD calibration check (analytic): real LD vs. moments-LD prediction at the "
                          f"{_cset_parts(w.cset)[0]} estimates ({_cset_parts(w.cset)[1] or 'best fit'}; "
                          f"{', '.join(REAL_ARMS)})",
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PARAMS=$(python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["parameters"]))' "{input.settings}")
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_ld_ppc.py \
            --config      "{input.cfg}" \
            --real-ld-pkl "{input.real_ld}" \
            --params      "$PARAMS" \
            --out-path    "{output.pdf}" \
            --title       "{params.title}"
        """


##############################################################################
# LD check, simulation-based: each replicate's LD in the real data's windows,
# then real vs. replicates. One arm only (replicates simulate one region).
##############################################################################
rule calibration_ld_windows:
    input:
        cfg  = ancient(EXP_CFG),
        vcf  = ancient(polarized_diploid_vcf(REAL_ARMS[0])),
    output:
        json = CALIB_LD_WINDOWS,
    threads: 1
    run:
        if len(REAL_ARMS) != 1:
            raise ValueError(f"the simulation-based LD check needs one real_data_analysis.arms entry, got {REAL_ARMS}")
        shell(r"""
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_ld_windows.py \
            --config "{input.cfg}" --real-vcf "{input.vcf}" \
            --r-bins "{R_BINS_STR}" --out "{output.json}"
        """)


rule calibration_ld_replicate:
    input:
        cfg     = ancient(EXP_CFG),
        sfs     = ancient(f"{CREP}/SFS.pkl"),
        windows = ancient(CALIB_LD_WINDOWS),
    output:
        mv = f"{CREP}/ld/means.varcovs.pkl",
    params:
        calibration_dir = lambda w: CDIR.format(cset=w.cset),
        trees           = lambda w: f"{CREP.format(cset=w.cset, rep=w.rep)}/tree_sequence.trees",
    threads: CALIB_LD_THREADS
    shell:
        r"""
        set -euo pipefail
        test -s "{params.trees}" || {{ echo "no {params.trees}: this set was simulated without tree sequences (calibration_keep_trees=false); re-simulate it to run the LD check" >&2; exit 1; }}
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_ld_replicate.py \
            --config          "{input.cfg}" \
            --calibration-dir "{params.calibration_dir}" \
            --replicate       {wildcards.rep} \
            --windows-json    "{input.windows}" \
            --workers         {threads}
        """


rule calibration_ld_sim_ppc:
    input:
        cfg     = ancient(EXP_CFG),
        real_ld = ancient(CALIB_REAL_LD),
        reps    = lambda w: _cset_reps(w, f"{CREP}/ld/means.varcovs.pkl"),
    output:
        png     = f"{CDIR}/ppc/calibration_ld_sim_ppc.png",
        csv     = f"{CDIR}/ppc/calibration_ld_sim_ppc.csv",
        summary = f"{CDIR}/ppc/calibration_ld_sim_ppc_summary.json",
    params:
        calibration_dir = lambda w: CDIR.format(cset=w.cset),
        title = lambda w: f"LD calibration check (simulations): {MODEL} {_cset_parts(w.cset)[0]} "
                          f"({_cset_parts(w.cset)[1] or 'best fit'}), real {', '.join(REAL_ARMS)} vs. "
                          f"calibration replicates",
    threads: 1
    shell:
        r"""
        set -euo pipefail
        PYTHONPATH={workflow.basedir} \
        python snakemake_scripts/calibration_ld_sim_ppc.py \
            --config          "{input.cfg}" \
            --calibration-dir "{params.calibration_dir}" \
            --real-ld-pkl     "{input.real_ld}" \
            --r-bins          "{R_BINS_STR}" \
            --out-dir         "$(dirname "{output.png}")" \
            --title           "{params.title}"
        """


##############################################################################
# Everything for one set: snakemake -s real_data.smk <REAL_FIT_ROOT>/<cset>/.calibration_done
##############################################################################
rule calibration_all:
    input:
        ppc    = f"{CDIR}/ppc/calibration_ppc.png",
        ld_ppc = f"{CDIR}/ppc/calibration_ld_ppc.pdf",
        ld_sim = (lambda w: [f"{CDIR.format(cset=w.cset)}/ppc/calibration_ld_sim_ppc.png"])
                 if CALIB_KEEP_TREES else [],
    output:
        touch(f"{CDIR}/.calibration_done"),
