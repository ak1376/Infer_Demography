#!/bin/bash
#SBATCH --job-name=real_calib_boot
#SBATCH --output=logs/real_calib_boot_%A_%a.out
#SBATCH --error=logs/real_calib_boot_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --partition=kern,kerngpu
#SBATCH --account=kernlab
#SBATCH --requeue

# Parametric bootstrap (calibration_bootstrap.smk) on SLURM: one array task per
# calibration replicate runs that replicate's restarts / LD / top-K / prediction
# in parallel on its CPUs; then one job writes the summary. Requeued or failed
# tasks resume where they stopped (per-restart outputs are kept).
#
# Usage (first launch submits the array + the dependent summary job):
#   sbatch bash_scripts/real_data/real_calibration_bootstrap.sh
#   BOOT_RESTARTS=100 BOOT_VARIANT=wo_FIM_wo_SFSresids BOOT_MODEL_KEY=xgboost \
#     sbatch bash_scripts/real_data/real_calibration_bootstrap.sh
# Dry run of one replicate first (no jobs run):  DRYRUN=1 bash <this script>
#
# run_calibration.sh BOOTSTRAP=1 submits this script's array and summary itself,
# each bootstrap replicate starting once its calibration replicate is done.
# BOOT_N_REPS bootstraps only replicates 0..N-1 (default: all
# calibration_n_replicates).

set -euo pipefail
mkdir -p logs

# Batch jobs don't always inherit an activated env; conda's scripts break under set -u.
if ! command -v snakemake >/dev/null 2>&1; then
    set +u
    source ~/miniforge3/etc/profile.d/conda.sh
    conda activate snakemake-env
    set -u
fi

ROOT="${ROOT:-/projects/kernlab/akapoor/Infer_Demography}"
source "$ROOT/bash_scripts/lib/lib_active_config.sh"
source "$ROOT/bash_scripts/lib/lib_real_data_config.sh"
CFG="$(resolve_cfg_path "$ROOT")"
load_real_data_config "$CFG"                       # sets REAL_FIT_ROOT

N_REPS=$(jq -r '.calibration_n_replicates // 20' "$CFG")
RESTARTS="${BOOT_RESTARTS:-$(jq -r '.num_optimizations' "$CFG")}"
VARIANT="${BOOT_VARIANT:-wo_FIM_wo_SFSresids}"
MODEL_KEY="${BOOT_MODEL_KEY:-xgboost}"
BOOT_DIR="${REAL_FIT_ROOT}/calibration_${VARIANT}${MODELING_SUFFIX}/${MODEL_KEY}/bootstrap"

run_smk() {
    snakemake --snakefile "$ROOT/calibration_bootstrap.smk" --directory "$ROOT" \
        --nolock --keep-going --rerun-incomplete --rerun-triggers mtime \
        --config active_experiment_config="$CFG" boot_restarts="$RESTARTS" boot_variant="$VARIANT" boot_model_key="$MODEL_KEY" \
                 ${BOOT_N_REPS:+boot_n_reps="$BOOT_N_REPS"} \
        "$@"
}

# Dry run: list what replicate 0 would run, then exit.
if [[ -n "${DRYRUN:-}" ]]; then
    run_smk -n "${BOOT_DIR}/replicate_0/restarts_${RESTARTS}/prediction/predictions_${MODEL_KEY}.json"
    exit 0
fi

# First launch: submit the per-replicate array, then the summary job after it.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" && -z "${BOOT_SUMMARY:-}" ]]; then
    jid=$(ROOT="$ROOT" BOOT_RESTARTS="$RESTARTS" BOOT_VARIANT="$VARIANT" BOOT_MODEL_KEY="$MODEL_KEY" \
          sbatch --parsable --array=0-"$((N_REPS - 1))" "$0")
    ROOT="$ROOT" BOOT_RESTARTS="$RESTARTS" BOOT_VARIANT="$VARIANT" BOOT_MODEL_KEY="$MODEL_KEY" BOOT_SUMMARY=1 \
        sbatch --dependency=afterany:"$jid" --cpus-per-task=1 --mem=4G --time=00:30:00 "$0"
    echo "Submitted array $jid (replicates 0..$((N_REPS - 1)), ${RESTARTS} restarts) + summary job"
    exit 0
fi

# Summary job: one row per replicate + bias/intervals, then the histograms.
# Same folder as BOOT_OUT in the rules: restarts_<N>, or restarts_<N>_reps<M>
# when only the first M replicates are bootstrapped.
if [[ -n "${BOOT_SUMMARY:-}" ]]; then
    BOOT_OUT="${BOOT_DIR}/restarts_${RESTARTS}"
    [[ -n "${BOOT_N_REPS:-}" && "$BOOT_N_REPS" != "$N_REPS" ]] && BOOT_OUT="${BOOT_OUT}_reps${BOOT_N_REPS}"
    run_smk -j 1 "${BOOT_OUT}/bootstrap_histograms.png"
    exit 0
fi

# Array task: everything for one replicate.
REP="$SLURM_ARRAY_TASK_ID"
echo "replicate=$REP restarts=$RESTARTS variant=$VARIANT model=$MODEL_KEY cpus=${SLURM_CPUS_PER_TASK}"
run_smk -j "${SLURM_CPUS_PER_TASK}" \
    "${BOOT_DIR}/replicate_${REP}/restarts_${RESTARTS}/prediction/predictions_${MODEL_KEY}.json"
