#!/bin/bash
#SBATCH --job-name=real_calib_boot
#SBATCH --output=logs/real_calib_boot_%A_%a.out
#SBATCH --error=logs/real_calib_boot_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --partition=kern,preempt,kerngpu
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

set -euo pipefail
mkdir -p logs

ROOT="${ROOT:-/projects/kernlab/akapoor/Infer_Demography}"
source "$ROOT/bash_scripts/lib/lib_active_config.sh"
source "$ROOT/bash_scripts/lib/lib_real_data_config.sh"
CFG="$(resolve_cfg_path "$ROOT")"
load_real_data_config "$CFG"                       # sets REAL_FIT_ROOT

N_REPS=$(jq -r '.calibration_n_replicates // 20' "$CFG")
RESTARTS="${BOOT_RESTARTS:-$(jq -r '.num_optimizations' "$CFG")}"
VARIANT="${BOOT_VARIANT:-wo_FIM_wo_SFSresids}"
MODEL_KEY="${BOOT_MODEL_KEY:-xgboost}"
BOOT_DIR="${REAL_FIT_ROOT}/calibration_${VARIANT}/${MODEL_KEY}/bootstrap"

run_smk() {
    snakemake --snakefile "$ROOT/calibration_bootstrap.smk" --directory "$ROOT" \
        --nolock --keep-going --rerun-incomplete --rerun-triggers mtime \
        --config boot_restarts="$RESTARTS" boot_variant="$VARIANT" boot_model_key="$MODEL_KEY" \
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

# Summary job: one row per replicate + bias/intervals.
if [[ -n "${BOOT_SUMMARY:-}" ]]; then
    run_smk -j 1 "${BOOT_DIR}/restarts_${RESTARTS}/bootstrap_summary.json"
    exit 0
fi

# Array task: everything for one replicate.
REP="$SLURM_ARRAY_TASK_ID"
echo "replicate=$REP restarts=$RESTARTS variant=$VARIANT model=$MODEL_KEY cpus=${SLURM_CPUS_PER_TASK}"
run_smk -j "${SLURM_CPUS_PER_TASK}" \
    "${BOOT_DIR}/replicate_${REP}/restarts_${RESTARTS}/prediction/predictions_${MODEL_KEY}.json"
