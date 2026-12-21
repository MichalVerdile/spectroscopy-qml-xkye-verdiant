#!/usr/bin/env bash
#SBATCH --job-name=finalize-nmr-shifts
#SBATCH --account=init
#SBATCH --partition=cpu_ia
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLBACKEND=Agg
.venv/bin/python scripts/summarize_cnn_nmr_spectral_shifts.py \
    --result-dir "benchmark/preprocessing_training/cnn_nmr_spectral_shifts/${RESULT_SET_ID:?Set RESULT_SET_ID}"
