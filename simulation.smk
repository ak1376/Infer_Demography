##############################################################################
# Simulated data: simulate -> SFS/LD inference -> combine_results
# Usage: snakemake -s simulation.smk -j <N>
##############################################################################
include: "rules/common.smk"
from src.ld_paths import all_inferences_name   # all_inferences[_maxr<r>].pkl

rule all:
    input:
        expand(f"experiments/{MODEL}/inferences/sim_{{sid}}/{all_inferences_name(CFG)}", sid=SIM_IDS),

include: "rules/simulation_rules.smk"
