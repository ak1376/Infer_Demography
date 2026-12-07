#!/bin/bash
# Launch calibration checks for several sets of real-data estimates at once.
# Each source gets its own replicate array and PPC job (see
# run_calibration.sh); they all run in parallel.
#
#   bash bash_scripts/real_data/run_all_calibrations.sh
#   SOURCES="xgboost moments" bash bash_scripts/real_data/run_all_calibrations.sh
#   DRY_RUN=1 bash bash_scripts/real_data/run_all_calibrations.sh
#   BOOTSTRAP=1 bash ...   also bootstrap the trained-model sources (xgboost)
#
# Any run_calibration.sh setting (VARIANT, N_REPS, MEM, TIME, ...) is passed
# through to every source.
set -uo pipefail

ROOT="${ROOT:-/projects/kernlab/akapoor/Infer_Demography}"
SOURCES="${SOURCES:-xgboost moments dadi momentsLD}"

failed=()
for s in $SOURCES; do
    echo "================ $s ================"
    # MODEL_KEY is cleared so it can't override SOURCE inside run_calibration.sh.
    # BOOTSTRAP=1 applies to trained models only; engine fits never bootstrap.
    boot="${BOOTSTRAP:-0}"
    case "$s" in moments|dadi|momentsLD) boot=0 ;; esac
    if ! SOURCE="$s" MODEL_KEY= BOOTSTRAP="$boot" ROOT="$ROOT" bash "$ROOT/bash_scripts/real_data/run_calibration.sh"; then
        failed+=("$s")
    fi
    echo
done

if (( ${#failed[@]} )); then
    echo "Not launched (see errors above): ${failed[*]}"
    exit 1
fi
echo "All launched. Check with: squeue -u \$USER -o '%.18i %.30j %.8T %.10M'"
