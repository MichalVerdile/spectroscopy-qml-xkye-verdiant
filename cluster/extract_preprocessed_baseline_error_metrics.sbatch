#!/usr/bin/env bash
# Extract per-class metrics from saved CNN/XGBoost test predictions; no training.
#SBATCH --job-name=fg-error-base
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

repo="/cluster/home/xkye/spectroscopy-qml-xkye-verdiant"
cd "${repo}"
mkdir -p logs benchmark/error_analysis/preprocessed_best_600/baselines
export PYTHONPATH="${repo}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python scripts/extract_baseline_per_class_metrics.py \
    --cnn-root /cluster/home/xkye/spectroscopy-qml-ablation-further-study/benchmark/preprocessing_training/dim_600/fir_gaussian_sqrt_snv \
    --xgb-root /cluster/home/xkye/spectroscopy-qml-bestpp-p15/benchmark/preprocessing_training/dim_600/fir_gaussian_sqrt_snv_xgb_learning_curves \
    --output-dir benchmark/error_analysis/preprocessed_best_600/baselines
