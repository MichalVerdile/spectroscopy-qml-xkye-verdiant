#!/usr/bin/env bash
#SBATCH --job-name=cnn-nmr-shifts
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TF_ENABLE_ONEDNN_OPTS=0
export TF_XLA_FLAGS=--tf_xla_auto_jit=0
modalities=(cnmr hnmr)
representations=(raw preprocessed)
modality="${modalities[SLURM_ARRAY_TASK_ID % 2]}"
representation="${representations[SLURM_ARRAY_TASK_ID / 2]}"
result_root="benchmark/preprocessing_training/cnn_nmr_spectral_shifts/${RESULT_SET_ID:?Set RESULT_SET_ID}"
mkdir -p "$result_root"
extra=()
if [[ "${SMOKE_ONLY:-0}" == 1 ]]; then
    extra=(--smoke)
    result_root="$result_root/smoke"
fi
.venv/bin/python scripts/evaluate_cnn_nmr_spectral_shifts.py \
    --modality "$modality" --representation "$representation" \
    --output "$result_root" "${extra[@]}"
