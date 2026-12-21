#!/usr/bin/env bash
# Aggregate mean spectra for hardest functional groups; no model training.
#SBATCH --job-name=fg-spectra-compare
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd /cluster/home/xkye/spectroscopy-qml-xkye-verdiant
mkdir -p logs outputs/hardest_functional_groups_comparison_20261122
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
.venv/bin/python scripts/build_hardest_group_spectral_comparison.py \
  --raw-summary outputs/raw_functional_group_error_analysis_20261122/per_class_summary_mean_sd.csv \
  --preprocessed-summary outputs/preprocessed_functional_group_error_analysis_20261122/per_class_summary_mean_sd.csv \
  --data-dir data/raw \
  --output-dir outputs/hardest_functional_groups_comparison_20261122
