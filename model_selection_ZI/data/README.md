# model_selection_ZI/data

Small inputs for the ZI model selection, kept here (in git) so `model_selection_ZI/`
runs anywhere the repo is checked out (e.g. Talapas), without the git-ignored
`ghost_ld/` and `factorial_ld/` folders they were made in. All are copies; the
originals were not changed.

| File | What it is | Copied from |
|---|---|---|
| `Chr2R.ZI.sexavg.ld.means.varcovs.pkl` | Real ZI LD (σ_D², σ_Dz per r bin; variances only), 173 ZI flies as 86 pseudo-diploid pairs, sex-averaged map, Andy's masked v2 VCF | `ghost_ld/results/ZI/sexavg/ld/means.varcovs.pkl` |
| `Chr2R.ZI.proj150.sfs.pkl` | Real ZI SFS (unfolded, projected to 150 chromosomes) | `model_selection_ZI/results/data/` |
| `Chr2R.ZI.proj150.sfs.meta.json` | Its effective length (sequence_length) and kept fraction (0.775) | `model_selection_ZI/results/data/` |
| `Chr2R.sexavg.genetic_map.txt` | Chr2R genetic map, Comeron × 0.5 (sex-averaged) | `factorial_ld/results/maps/sexavg/Chr2R/genetic_map.txt` |
| `Chr2R.ZI.ld_windows.json` | The 142 real 100 kb LD windows, so simulations are cut in the same places (made from the real phased VCF with `snakemake_scripts/calibration_ld_windows.py`; its `real_vcf` entry is a poppy path, for the record only) | `results/ghost_pulse_mig_size_change/sim_study/sims/ld_windows.json` |

Read by: `scripts/ld_data.py` (LD), `scripts/sfs_data.py` (SFS), `sims/config.yaml` (map, windows, SFS meta).
