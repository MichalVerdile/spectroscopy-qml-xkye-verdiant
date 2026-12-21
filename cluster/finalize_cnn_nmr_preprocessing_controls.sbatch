#!/usr/bin/env bash
#SBATCH --job-name=finalize-ppctrl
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

for config_name in fir fir_sqrt_snv; do
    experiment_dir="$PWD/benchmark/preprocessing_training/dim_600/${config_name}"
    "$python" scripts/summarize_raw_nmr_cnn_k11.py --experiment-dir "$experiment_dir"
    "$python" scripts/plot_raw_nmr_cnn_k11_learning_curves.py \
        --experiment-dir "$experiment_dir" \
        --title-regime "600-point CNN — ${config_name}"
done

echo "CNN NMR preprocessing-control summaries and learning curves completed."
