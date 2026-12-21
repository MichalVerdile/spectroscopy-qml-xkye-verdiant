#!/usr/bin/env bash
# Extract per-class metrics from saved raw CNN predictions; no training or inference.
#SBATCH --job-name=fg-raw-cnn
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd /cluster/home/xkye/spectroscopy-qml-xkye-verdiant
mkdir -p logs benchmark/error_analysis/raw/baselines
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python scripts/extract_baseline_per_class_metrics.py \
  --cnn-root benchmark/preprocessing_training/raw_native_learning_curves \
  --xgb-root benchmark/preprocessing_training/raw_xgboost_not_used \
  --allow-missing-xgb \
  --output-dir benchmark/error_analysis/raw/baselines
