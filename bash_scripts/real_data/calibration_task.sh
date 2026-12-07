#!/bin/bash
#SBATCH --account=kernlab
#SBATCH --requeue
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=akapoor@uoregon.edu
# One calibration step as a SLURM job: builds one Snakemake target of
# real_data.smk (rules/calibration_rules.smk) with only that step's rules
# allowed, so it never re-runs anything upstream. Submitted by
# run_calibration.sh, which sets the resources and:
#   TARGET   the file to build; "{rep}" is replaced by SLURM_ARRAY_TASK_ID
#   RULES    the rules allowed to run (space-separated)
#   CFG      experiment config
#   N_REPS   calibration_n_replicates for this run
#   FORCE=1  rebuild TARGET even if it exists (re-simulating replicates that
#            lack the tree sequence the LD check / bootstrap need)
set -euo pipefail
: "${ROOT:?}" "${CFG:?}" "${TARGET:?}" "${RULES:?}" "${N_REPS:?}"

if [[ "$TARGET" == *"{rep}"* ]]; then
    REP="${SLURM_ARRAY_TASK_ID:?TARGET has {rep}, so this must run as an array task}"
    TARGET="${TARGET//\{rep\}/$REP}"
fi

# conda's activation scripts read unset variables, so they fail under set -u.
set +u
source ~/miniforge3/etc/profile.d/conda.sh
conda activate snakemake-env
set -u
cd "$ROOT"

echo "target=$TARGET rules=$RULES force=${FORCE:-0} cpus=${SLURM_CPUS_PER_TASK:-1}"
# shellcheck disable=SC2086  # RULES is a list
snakemake --snakefile "$ROOT/real_data.smk" --directory "$ROOT" \
    --nolock --keep-going --rerun-incomplete --rerun-triggers mtime \
    --config active_experiment_config="$CFG" calibration_n_replicates="$N_REPS" \
    --allowed-rules $RULES \
    -j "${SLURM_CPUS_PER_TASK:-1}" \
    ${FORCE:+$( [[ "$FORCE" == 1 ]] && echo --force )} \
    "$TARGET"
