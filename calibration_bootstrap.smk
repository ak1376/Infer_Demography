##############################################################################
# Parametric bootstrap of a real-data prediction.
#
# real_data.smk simulated calibration replicates at a trained model's real-data
# prediction (calibration_<variant>/<model_key>/replicate_<rep>/). This
# workflow treats each replicate as if it were the real data -- the same
# moments/dadi SFS fits, the same LD windows + MomentsLD fit, the same top-K
# aggregation and feature normalization -- pushes it through the same trained
# model, and summarizes the resulting predictions (one row per replicate)
# against the parameters the replicates were simulated at.
#
# Read-only on everything real_data.smk made: outputs go under
#   <REAL_FIT_ROOT>/calibration_<variant>/<model_key>/bootstrap/
#
# Usage:
#   snakemake -s calibration_bootstrap.smk --cores <N> --keep-going --rerun-incomplete
# Options (snakemake --config KEY=VALUE):
#   boot_variant   modeling variant to bootstrap   (default wo_FIM_wo_SFSresids)
#   boot_model_key trained model to bootstrap      (default xgboost)
#   boot_restarts  optimizer restarts per engine   (default num_optimizations,
#                  i.e. the same number the real data got)
#   boot_n_reps    bootstrap only the first N replicates (default: all
#                  calibration_n_replicates); summary goes to <tag>_reps<N>/
#   boot_ld_threads LD windows computed at once per replicate (default 8)
##############################################################################
include: "rules/common.smk"
include: "rules/calibration_bootstrap_rules.smk"

rule all:
    default_target: True
    input:
        expand(rules.boot_plot_histograms.output.png,
               variant=BOOT_VARIANT, model_key=BOOT_MODEL_KEY),
