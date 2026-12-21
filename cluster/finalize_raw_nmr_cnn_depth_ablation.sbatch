#!/usr/bin/env bash

#SBATCH --job-name=finalize-depth
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
python="${PYTHON:-.venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

for depth in d8 d12; do
    experiment_dir="$PWD/benchmark/preprocessing_training/raw_native_cnn_k11_${depth}"
    "$python" scripts/summarize_raw_nmr_cnn_k11.py --experiment-dir "$experiment_dir"
    "$python" scripts/plot_raw_nmr_cnn_k11_learning_curves.py --experiment-dir "$experiment_dir"
done

echo "Depth-ablation summaries and learning curves completed."
