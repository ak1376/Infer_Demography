#!/bin/bash
# Calibration checks for one set of real-data estimates (a trained model's
# prediction, or a moments / dadi / Moments-LD best fit), on SLURM. Every step
# is a Snakemake target of real_data.smk (rules/calibration_rules.smk), run by
# calibration_task.sh with only that step's rules allowed.
#
# Run on the login node with bash (not sbatch). It writes the set's
# simulation_settings.json (and the LD windows) right away, then submits:
#   1. simulation replicates, one array task each      calibration_simulate
#   2. SFS check once they are all done                calibration_ppc
#   3. analytic LD check (needs no replicates)         calibration_ld_ppc
#   4. LD of each replicate, as its simulation ends    calibration_ld_replicate
#      and the LD check against the replicates         calibration_ld_sim_ppc
#   5. BOOTSTRAP=1 (trained models): the parametric bootstrap
#      (calibration_bootstrap.smk via real_calibration_bootstrap.sh), each
#      bootstrap replicate starting as soon as its simulation ends
# To launch several sources at once, use run_all_calibrations.sh.
#
# Settings (all optional, as environment variables):
#   SOURCE     a trained model (xgboost, random_forest, linear_ridge, ...) or an
#              engine fit (moments, dadi, momentsLD)          default xgboost
#   VARIANT    modeling variant, trained models only          default wo_FIM_wo_SFSresids
#   N_REPS     replicates                     default calibration_n_replicates in the config
#   LD_CHECK=0 skip the simulation-based LD check (4)
#   RESIMULATE=1  allow re-simulating finished replicates that have no tree
#              sequence when the LD check / bootstrap needs one (otherwise: error)
#   MEM, TIME  per simulation replicate   default from sim_resource_tiers (slim)
#                                         or 8G / 02:00:00 (msprime)
#   PARTITION  simulation partitions      default kern,kerngpu,computelong
#              (never preempt by default: a bumped SLiM run restarts from zero)
#   LD_CPUS, LD_MEM, LD_TIME, LD_PARTITION   per LD replicate  default 16 / 16G / 02:00:00 / kern,preempt
#   BOOTSTRAP=1, BOOT_RESTARTS (default num_optimizations), BOOT_CPUS/BOOT_MEM/BOOT_TIME (32 / 32G / 12:00:00)
#   CFG_PATH   experiment config            default: active_experiment_config in model_config.yaml
#   DRY_RUN=1  print the sbatch commands instead of submitting
# Simulation settings live in the experiment config: engine, and for slim
# calibration_coverage (predicted | random | <percent>); calibration_keep_trees
# (default true; the LD check and the bootstrap need the tree sequences);
# experiments_root (default experiments) for where everything is.
#
# Examples:
#   bash bash_scripts/real_data/run_calibration.sh
#   SOURCE=moments bash bash_scripts/real_data/run_calibration.sh
#   BOOTSTRAP=1 BOOT_RESTARTS=100 bash bash_scripts/real_data/run_calibration.sh
#   CFG_PATH=config_files/<neutral config>.json BOOTSTRAP=1 bash bash_scripts/real_data/run_calibration.sh
#
# Output: <REAL_FIT_ROOT>/calibration_<VARIANT>/<SOURCE>/ (trained models) or
# <REAL_FIT_ROOT>/calibration_engine_fits/<SOURCE>/ (engine fits), with
# simulation_settings.json, replicate_<i>/, ppc/, bootstrap/. Rerunning only
# submits what is missing; new estimates for a folder that already has
# replicates stop with an error (calibration_settings.py).
set -euo pipefail

ROOT="${ROOT:-/projects/kernlab/akapoor/Infer_Demography}"
cd "$ROOT"
set +u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate snakemake-env
set -u
source "$ROOT/bash_scripts/lib/lib_active_config.sh"
source "$ROOT/bash_scripts/lib/lib_real_data_config.sh"
CFG="$(resolve_cfg_path "$ROOT")"
load_real_data_config "$CFG"   # MODEL, REAL_FIT_ROOT, REAL_ARMS, ...

SOURCE="${SOURCE:-${MODEL_KEY:-xgboost}}"
VARIANT="${VARIANT:-wo_FIM_wo_SFSresids}"
N_REPS="${N_REPS:-$(jq -r '.calibration_n_replicates // 20' "$CFG")}"
LD_CHECK="${LD_CHECK:-1}"
BOOTSTRAP="${BOOTSTRAP:-0}"
DRY_RUN="${DRY_RUN:-0}"
ENGINE=$(jq -r '.engine' "$CFG")
KEEP_TREES=$(jq -r 'if .calibration_keep_trees == false then 0 else 1 end' "$CFG")

case "$SOURCE" in
    moments|dadi)           IS_ENGINE_FIT=1; CSET="calibration_engine_fits/$SOURCE" ;;
    momentsLD)              IS_ENGINE_FIT=1; CSET="calibration_engine_fits/${SOURCE}${MODELING_SUFFIX}" ;;
    *)                      IS_ENGINE_FIT=0; CSET="calibration_${VARIANT}${MODELING_SUFFIX}/$SOURCE" ;;
esac
CDIR="${REAL_FIT_ROOT}/${CSET}"

if (( BOOTSTRAP )) && (( IS_ENGINE_FIT )); then
    echo "ERROR: BOOTSTRAP=1 is for trained models only (it reruns the model on each replicate), not $SOURCE" >&2; exit 1
fi
if (( LD_CHECK )) && (( ${#REAL_ARMS[@]} != 1 )); then
    echo "NOTE: the simulation-based LD check needs one arm (got ${REAL_ARMS[*]}); skipping it"; LD_CHECK=0
fi
if (( LD_CHECK || BOOTSTRAP )) && (( ! KEEP_TREES )); then
    echo "ERROR: the LD check and the bootstrap need tree sequences, but the config has calibration_keep_trees=false (use LD_CHECK=0 without BOOTSTRAP)" >&2; exit 1
fi

run() {
    if (( DRY_RUN )); then { printf '[dry run]'; printf ' %q' "$@"; echo; } >&2; echo "DRYRUN"
    else "$@"; fi
}
smk_local() {   # build a cheap target right here (login node)
    snakemake --snakefile "$ROOT/real_data.smk" --directory "$ROOT" --nolock --rerun-triggers mtime \
        --config active_experiment_config="$CFG" calibration_n_replicates="$N_REPS" \
        -j 1 --quiet rules "$@"
}

# ---- 0. settings (+ guard) and LD windows, right here ------------------------
SETTINGS="$CDIR/simulation_settings.json"
WINDOWS="${REAL_FIT_ROOT}/calibration_ld_windows.json"
if (( DRY_RUN )); then
    smk_local -n --allowed-rules calibration_settings -- "$SETTINGS"
else
    smk_local --allowed-rules calibration_settings -- "$SETTINGS"
    (( LD_CHECK )) && smk_local --allowed-rules calibration_ld_windows -- "$WINDOWS"
fi

# ---- per-replicate resources (slim: the sim_resource_tiers entry of the largest N)
if [[ -f "$SETTINGS" && "$ENGINE" == slim ]]; then
    read -r TIER_MEM TIER_TIME < <(python -I -c "
import json,sys
cfg=json.load(open(sys.argv[1])); p=json.load(open(sys.argv[2]))['parameters']
n=max(v for k,v in p.items() if k.startswith('N_'))
tiers=cfg.get('sim_resource_tiers') or [{'mem':'96G','time':'5-00:00:00'}]
t=next(t for t in tiers if 'max_N' not in t or n<=float(t['max_N']))
print(t['mem'], t['time'])" "$CFG" "$SETTINGS")
else
    TIER_MEM=8G; TIER_TIME=02:00:00
fi
MEM="${MEM:-$TIER_MEM}"; TIME="${TIME:-$TIER_TIME}"
PARTITION="${PARTITION:-kern,kerngpu,computelong}"

# ---- what still has to be simulated ---------------------------------------------
# No SFS yet, or no tree sequence while the LD check / bootstrap needs one.
NEED_TREES=$(( (LD_CHECK || BOOTSTRAP) ? 1 : 0 ))
SIM_TODO=()
for (( i = 0; i < N_REPS; i++ )); do
    if [[ ! -s "$CDIR/replicate_${i}/SFS.pkl" ]] ||
       { (( NEED_TREES )) && [[ ! -s "$CDIR/replicate_${i}/tree_sequence.trees" ]]; }; then
        SIM_TODO+=("$i")
    fi
done
# Re-simulating finished replicates only to get their trees is expensive
# (days under slim), so it needs RESIMULATE=1.
N_NO_TREES=0
for i in "${SIM_TODO[@]}"; do [[ -s "$CDIR/replicate_${i}/SFS.pkl" ]] && N_NO_TREES=$((N_NO_TREES + 1)); done
if (( N_NO_TREES && ! ${RESIMULATE:-0} )); then
    echo "ERROR: $N_NO_TREES finished replicates in $CDIR have no tree sequence, which the LD check / bootstrap need." >&2
    echo "       RESIMULATE=1 re-simulates them (same seeds), or LD_CHECK=0 skips the LD check." >&2
    exit 1
fi
declare -A SIMULATING=()
for i in "${SIM_TODO[@]}"; do SIMULATING[$i]=1; done

echo "source:      $SOURCE  -> $CDIR"
echo "simulate:    $ENGINE, $N_REPS replicates, ${#SIM_TODO[@]} to run (mem=$MEM time=$TIME partition=$PARTITION)"

mkdir -p logs
TASK="$ROOT/bash_scripts/real_data/calibration_task.sh"
TAG="$SOURCE"
ENV_BASE="ALL,ROOT=$ROOT,CFG=$CFG,N_REPS=$N_REPS"

# Array of TASK building TARGET for the replicate indices "$@"; replicates
# still being simulated wait for their own simulation (aftercorr). Uses RES.
# Prints the job ids.
submit_per_rep() {
    local target="$1" rules="$2" name="$3"; shift 3
    local wait=() ready=() i ids=()
    for i in "$@"; do if [[ -n "${SIMULATING[$i]:-}" ]]; then wait+=("$i"); else ready+=("$i"); fi; done
    if (( ${#wait[@]} )); then
        ids+=("$(run sbatch --parsable --array="$(IFS=,; echo "${wait[*]}")" --dependency="aftercorr:${SIM_JID}" \
            --export="$ENV_BASE,TARGET=$target,RULES=$rules" --job-name="$name" "${RES[@]}" \
            --output="logs/${name}_%A_%a.out" --error="logs/${name}_%A_%a.err" "$TASK" | tail -1)")
    fi
    if (( ${#ready[@]} )); then
        ids+=("$(run sbatch --parsable --array="$(IFS=,; echo "${ready[*]}")" \
            --export="$ENV_BASE,TARGET=$target,RULES=$rules" --job-name="$name" "${RES[@]}" \
            --output="logs/${name}_%A_%a.out" --error="logs/${name}_%A_%a.err" "$TASK" | tail -1)")
    fi
    echo "${ids[*]:-}"
}
after() {   # --dependency=afterany on the given job ids, or nothing
    local ids; ids=$(echo "$*" | xargs)
    [[ -n "$ids" ]] && echo "--dependency=afterany:${ids// /:}" || true
}
single_job() {   # name target rules [sbatch args...]
    local name="$1" target="$2" rules="$3"; shift 3
    run sbatch --parsable --account=kernlab --partition=kern,kerngpu,preempt --cpus-per-task=1 --mem=8G \
        --time=00:30:00 --job-name="$name" --output="logs/${name}_%j.out" --error="logs/${name}_%j.err" \
        --export="$ENV_BASE,TARGET=$target,RULES=$rules" "$@" "$TASK" | tail -1
}

# ---- 1. simulations --------------------------------------------------------------
SIM_JID=""
if (( ${#SIM_TODO[@]} )); then
    SIM_JID=$(run sbatch --parsable --array="$(IFS=,; echo "${SIM_TODO[*]}")" \
        --export="$ENV_BASE,TARGET=$CDIR/replicate_{rep}/SFS.pkl,RULES=calibration_simulate,FORCE=1" \
        --account=kernlab --partition="$PARTITION" --cpus-per-task=1 --mem="$MEM" --time="$TIME" \
        --job-name="calib_sim_${TAG}" --output="logs/calib_sim_${TAG}_%A_%a.out" \
        --error="logs/calib_sim_${TAG}_%A_%a.err" "$TASK" | tail -1)
    echo "simulations: job $SIM_JID"
fi

# ---- 2. SFS check, 3. analytic LD check -------------------------------------------
# shellcheck disable=SC2046  # after() prints zero or one argument
PPC_JID=$(single_job "calib_ppc_${TAG}" "$CDIR/ppc/calibration_ppc.png" calibration_ppc $(after "$SIM_JID"))
LDA_JID=$(single_job "calib_ld_ppc_${TAG}" "$CDIR/ppc/calibration_ld_ppc.pdf" calibration_ld_ppc)
echo "SFS check:   job $PPC_JID -> $CDIR/ppc/calibration_ppc.png"
echo "LD analytic: job $LDA_JID -> $CDIR/ppc/calibration_ld_ppc.pdf"

# ---- 4. simulation-based LD check --------------------------------------------------
if (( LD_CHECK )); then
    LD_TODO=()
    for (( i = 0; i < N_REPS; i++ )); do
        if [[ -n "${SIMULATING[$i]:-}" || ! -s "$CDIR/replicate_${i}/ld/means.varcovs.pkl" ]]; then
            LD_TODO+=("$i")
        fi
    done
    RES=(--account=kernlab --partition="${LD_PARTITION:-kern,preempt}" --cpus-per-task="${LD_CPUS:-16}"
         --mem="${LD_MEM:-16G}" --time="${LD_TIME:-02:00:00}")
    LD_JIDS=""
    if (( ${#LD_TODO[@]} )); then
        LD_JIDS=$(submit_per_rep "$CDIR/replicate_{rep}/ld/means.varcovs.pkl" calibration_ld_replicate \
            "calib_ld_${TAG}" "${LD_TODO[@]}")
    fi
    # shellcheck disable=SC2046
    LDS_JID=$(single_job "calib_ld_sim_ppc_${TAG}" "$CDIR/ppc/calibration_ld_sim_ppc.png" calibration_ld_sim_ppc \
        $(after "$SIM_JID $LD_JIDS"))
    echo "LD replicates: ${#LD_TODO[@]} to run${LD_JIDS:+ (jobs $LD_JIDS)}"
    echo "LD sim check:  job $LDS_JID -> $CDIR/ppc/calibration_ld_sim_ppc.png"
fi

# ---- 5. parametric bootstrap --------------------------------------------------------
if (( BOOTSTRAP )); then
    BOOT_RESTARTS="${BOOT_RESTARTS:-$(jq -r '.num_optimizations' "$CFG")}"
    BOOT_SCRIPT="$ROOT/bash_scripts/real_data/real_calibration_bootstrap.sh"
    BOOT_ENV="ALL,ROOT=$ROOT,CFG_PATH=$CFG,BOOT_RESTARTS=$BOOT_RESTARTS,BOOT_VARIANT=$VARIANT,BOOT_MODEL_KEY=$SOURCE,BOOT_N_REPS=$N_REPS"
    BOOT_RES=(--account=kernlab --partition=kern,kerngpu --cpus-per-task="${BOOT_CPUS:-32}"
              --mem="${BOOT_MEM:-32G}" --time="${BOOT_TIME:-12:00:00}")
    WAIT=(); READY=()
    for (( i = 0; i < N_REPS; i++ )); do
        [[ -s "$CDIR/bootstrap/replicate_${i}/restarts_${BOOT_RESTARTS}/prediction/predictions_${SOURCE}.json" ]] && continue
        if [[ -n "${SIMULATING[$i]:-}" ]]; then WAIT+=("$i"); else READY+=("$i"); fi
    done
    BJIDS=()
    if (( ${#WAIT[@]} )); then
        BJIDS+=("$(run sbatch --parsable --array="$(IFS=,; echo "${WAIT[*]}")" --export="$BOOT_ENV" \
            --dependency="aftercorr:${SIM_JID}" "${BOOT_RES[@]}" "$BOOT_SCRIPT" | tail -1)")
    fi
    if (( ${#READY[@]} )); then
        BJIDS+=("$(run sbatch --parsable --array="$(IFS=,; echo "${READY[*]}")" --export="$BOOT_ENV" \
            "${BOOT_RES[@]}" "$BOOT_SCRIPT" | tail -1)")
    fi
    # shellcheck disable=SC2046
    BSJID=$(run sbatch --parsable $(after "${BJIDS[*]:-}") --export="$BOOT_ENV,BOOT_SUMMARY=1" \
        --account=kernlab --partition=kern,kerngpu --cpus-per-task=1 --mem=4G --time=00:30:00 \
        "$BOOT_SCRIPT" | tail -1)
    echo "bootstrap:   ${#WAIT[@]} replicates wait for their simulation, ${#READY[@]} can start now;" \
         "${BOOT_RESTARTS} restarts; jobs ${BJIDS[*]:-none} / summary $BSJID -> $CDIR/bootstrap/"
fi

if (( DRY_RUN )); then echo "(dry run: nothing submitted)"
else echo "Check with: squeue -u \$USER -o '%.18i %.30j %.8T %.10M'"; fi
