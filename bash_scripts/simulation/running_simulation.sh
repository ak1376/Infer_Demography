#!/bin/bash
#SBATCH --job-name=sim_job_array                # Job name
#SBATCH --output=logs/simulation_%A_%a.out      # Standard output log file (%A is job ID, %a is the array index)
#SBATCH --error=logs/simulation_%A_%a.err       # Standard error log file
#SBATCH --time=1-00:00:00                        # Time limit (msprime at N_ANC > ~740k exceeded 18 h). SLiM: per-tier --time from sim_resource_tiers
#SBATCH --cpus-per-task=2                       # Number of CPU cores per task
#SBATCH --mem=8G                                 # Memory per task (msprime peak ~3 GB). SLiM: per-tier --mem from sim_resource_tiers
#SBATCH --partition=kern,kerngpu,computelong,preempt     # Not preempt: a multi-day SLiM run would restart from zero
#SBATCH --account=kernlab                       # Account to use
#SBATCH --requeue                               # Requeue on preemption
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=akapoor@uoregon.edu
#SBATCH --verbose

# Batch size per array task; total task count comes from the active
# experiment config's num_draws (NOT hardcoded) via lib_active_config.sh.
# Overridable so master_script.sh can export the exact value it used to
# size the --array range it submits this script with.
BATCH_SIZE="${BATCH_SIZE:-1}"

ROOT="${ROOT:-/projects/kernlab/akapoor/Infer_Demography}"
source "$ROOT/bash_scripts/lib/lib_active_config.sh"
CFG_PATH="$(resolve_cfg_path "$ROOT")"
EXPERIMENT_CONFIG_FILE="$CFG_PATH"

TOTAL_TASKS=$(jq -r '.num_draws' "$EXPERIMENT_CONFIG_FILE")

# Optional: SIM_ID_FILE lists one simulation ID per line (written by
# snakemake_scripts/tier_sim_ids.py for configs with sim_resource_tiers).
# Array index i then runs the IDs on lines [i*BATCH_SIZE, (i+1)*BATCH_SIZE)
# of that file instead of IDs i*BATCH_SIZE.. directly. Unset = old behavior.
SIM_ID_FILE="${SIM_ID_FILE:-}"
if [[ -n "$SIM_ID_FILE" ]]; then
    mapfile -t SIM_IDS < "$SIM_ID_FILE"
    TOTAL_TASKS=${#SIM_IDS[@]}
fi

# First launch (no array id yet): compute the correct --array range from
# num_draws and resubmit as an array, instead of ever requesting a fixed
# huge array regardless of what the active config actually needs — that
# mismatch (0-4999 vs. num_draws=10) is what trips QOSMaxSubmitJobPerUserLimit.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    NUM_ARRAY=$(( (TOTAL_TASKS + BATCH_SIZE - 1) / BATCH_SIZE - 1 ))
    echo "Submitting array 0..${NUM_ARRAY} (num_draws=${TOTAL_TASKS} from ${EXPERIMENT_CONFIG_FILE})"
    sbatch --array=0-"$NUM_ARRAY" "$0" "$@"
    exit 0
fi

# Extract the values from the JSON config
DEMOGRAPHIC_MODEL=$(jq -r '.demographic_model' $EXPERIMENT_CONFIG_FILE)
DADI_ANALYSIS=$(jq -r '.dadi_analysis' $EXPERIMENT_CONFIG_FILE)
MOMENTS_ANALYSIS=$(jq -r '.moments_analysis' $EXPERIMENT_CONFIG_FILE)
MOMENTS_LD_ANALYSIS=$(jq -r '.momentsLD_analysis' $EXPERIMENT_CONFIG_FILE)
SEED=$(jq -r '.seed' $EXPERIMENT_CONFIG_FILE)
NUM_SIMS_PRETRAIN=$(jq -r '.num_sims_pretrain' $EXPERIMENT_CONFIG_FILE)
K=$(jq -r '.k' $EXPERIMENT_CONFIG_FILE)
TOP_VALUES_K=$(jq -r '.top_values_k' $EXPERIMENT_CONFIG_FILE)

# Function to convert lowercase true/false to True/False
capitalize_bool() {
    if [ "$1" == "true" ]; then
        echo "True"
    elif [ "$1" == "false" ]; then
        echo "False"
    else
        echo "$1"
    fi
}

DADI_ANALYSIS=$(capitalize_bool $DADI_ANALYSIS)
MOMENTS_ANALYSIS=$(capitalize_bool $MOMENTS_ANALYSIS)
MOMENTS_LD_ANALYSIS=$(capitalize_bool $MOMENTS_LD_ANALYSIS)

# Only measure the time for the full execution of the entire job array
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
    # Start timing at the beginning of the first job array task
    overall_start_time=$(date +%s)
    echo "Overall start time recorded: $overall_start_time"
fi

# Calculate the starting and ending TASK_IDs for this batch
BATCH_START=$((SLURM_ARRAY_TASK_ID * BATCH_SIZE))
BATCH_END=$(((SLURM_ARRAY_TASK_ID + 1) * BATCH_SIZE - 1))

# Ensure that BATCH_END does not exceed TOTAL_TASKS
if [ "$BATCH_END" -ge "$TOTAL_TASKS" ]; then
    BATCH_END=$((TOTAL_TASKS - 1))
fi

# build a handy prefix once …
EXP_ROOT="/projects/kernlab/akapoor/Infer_Demography/experiments/${DEMOGRAPHIC_MODEL}/simulations"

# Outputs of rule simulate (rules/simulation_rules.smk), relative to a sim dir.
SIM_OUTPUTS=(SFS.pkl sampled_params.pkl demes.png bgs.meta.json tree_sequence.trees)

# Snakemake's "incomplete" marker for a file: .snakemake/incomplete/<urlsafe b64 of path>
incomplete_marker() {
    printf '%s' "$1" | base64 -w0 | tr '+/' '-_'
}

# Run Snakemake rule for each task in the batch
FAILED_IDS=()
for TASK_ID in $(seq $BATCH_START $BATCH_END); do
    if [[ -n "$SIM_ID_FILE" ]]; then
        PAD_ID="${SIM_IDS[$TASK_ID]}"
    else
        PAD_ID=$(printf "$TASK_ID")   # 0 → 00, 1 → 01 …
    fi

    REL_DIR="experiments/${DEMOGRAPHIC_MODEL}/simulations/${PAD_ID}"
    SIM_DIR="${ROOT}/${REL_DIR}"
    DONE_FILE="${SIM_DIR}/.done"

    # .done is write-protected and only touched after simulation.py succeeds,
    # so it means "this sim finished". If the job that wrote it was killed
    # (scancel/preemption) before Snakemake cleared its incomplete markers,
    # --rerun-incomplete would force a rerun and then die with
    # ProtectedOutputException on .done. Handle both cases here instead.
    if [[ -e "$DONE_FILE" ]]; then
        # tree_sequence.trees is temp(): materialize_sim_vcf's whole-genome
        # VCF replaces it, after which Snakemake deletes it. Either counts.
        FULL_VCF="${ROOT}/experiments/${DEMOGRAPHIC_MODEL}/inferences/sim_${PAD_ID}/MomentsLD/windows/full_genome.vcf.gz"
        all_present=true
        for f in "${SIM_OUTPUTS[@]}"; do
            if [[ "$f" == tree_sequence.trees && -s "$FULL_VCF" ]]; then continue; fi
            [[ -s "${SIM_DIR}/${f}" ]] || { all_present=false; break; }
        done

        if $all_present; then
            # Finished sim: drop any stale incomplete markers (what Snakemake
            # itself removes on normal job completion) so later pipeline runs
            # with --rerun-incomplete don't hit the same error, then skip.
            # (--cleanup-metadata doesn't touch these markers.)
            for f in "${SIM_OUTPUTS[@]}" .done; do
                marker="${ROOT}/.snakemake/incomplete/$(incomplete_marker "${REL_DIR}/${f}")"
                if [[ -e "$marker" ]]; then
                    echo "sim ${PAD_ID}: complete but ${f} marked incomplete; removing stale marker"
                    rm -f "$marker"
                fi
            done
            echo "sim ${PAD_ID}: already complete (.done + all outputs present); skipping"
            continue
        fi

        # .done without its outputs: stale sentinel. Remove it so Snakemake
        # can regenerate the sim instead of refusing to touch a protected file.
        echo "sim ${PAD_ID}: .done present but outputs missing/empty; removing stale .done to rerun"
        chmod u+w "$DONE_FILE" && rm -f "$DONE_FILE"
    fi

    if ! snakemake -j "$SLURM_CPUS_PER_TASK" \
      --snakefile "${ROOT}/simulation.smk" \
      --directory "$ROOT" \
      --nolock \
      --rerun-incomplete \
      "${REL_DIR}/tree_sequence.trees"; then
        echo "sim ${PAD_ID}: snakemake FAILED" >&2
        FAILED_IDS+=("$PAD_ID")
    fi
done

# Calculate the overall elapsed time only at the last task in the array
if [ "$SLURM_ARRAY_TASK_ID" -eq $((TOTAL_TASKS / BATCH_SIZE - 1)) ]; then
    overall_end_time=$(date +%s)
    echo "Overall end time recorded: $overall_end_time"
    
    # Ensure both start and end times are set before calculating elapsed time
    if [[ -n "$overall_start_time" && -n "$overall_end_time" ]]; then
        # Calculate and print the overall elapsed time
        overall_elapsed_time=$((overall_end_time - overall_start_time))
        echo "Total time taken for the entire job array: $overall_elapsed_time seconds"
    else
        echo "Error: Start time or end time not set properly."
    fi
fi
# Propagate failures to Slurm so a failed sim shows as FAILED, not COMPLETED.
if (( ${#FAILED_IDS[@]} )); then
    echo "Failed simulation IDs in this task: ${FAILED_IDS[*]}" >&2
    exit 1
fi
