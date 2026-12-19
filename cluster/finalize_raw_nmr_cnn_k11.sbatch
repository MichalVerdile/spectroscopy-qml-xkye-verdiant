#!/usr/bin/env bash
# Collect timings/scores and generate the same native-axis, individual-seed,
# and normalized qualitative learning curves as in the earlier result package.

#SBATCH --job-name=finalize-cnn-k11
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

python="${PYTHON:-.venv/bin/python}"
storage_repo="${RAW_STORAGE_REPO:-$PWD}"
experiment_dir="${RAW_CNN_K11_EXPERIMENT_DIR:-$storage_repo/benchmark/preprocessing_training/raw_native_cnn_k11_hierarchical}"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

"$python" scripts/summarize_raw_nmr_cnn_k11.py \
    --experiment-dir "$experiment_dir"

"$python" scripts/plot_raw_nmr_cnn_k11_learning_curves.py \
    --experiment-dir "$experiment_dir"

echo "Summary: $experiment_dir/modality_summary.csv"
echo "Learning curves: $experiment_dir/learning_curve_package"
