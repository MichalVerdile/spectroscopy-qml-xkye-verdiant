#!/usr/bin/env bash
# Measure raw-read -> FIR/Gaussian/sqrt/SNV -> cache-write wall time.
# One task runs at a time to avoid disk-I/O contention between modalities.
# No model training is started and existing benchmark caches are not reused.
#SBATCH --job-name=measure-preproc600
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --array=0-4%1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

modalities=(cnmr hnmr ir msms_neg msms_pos)
modality="${modalities[SLURM_ARRAY_TASK_ID]}"
preprocessing="resample=fir,smooth=gaussian:2,repr=sqrt,norm=snv"
result_root="benchmark/preprocessing_timing/fir_gaussian_sqrt_snv_600/${SLURM_ARRAY_JOB_ID}"
cache_root="data/cache/preprocessing_timing/${SLURM_ARRAY_JOB_ID}/${modality}"

mkdir -p "${result_root}" "${cache_root}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Measuring modality=${modality}, input_dim=600, preprocessing=${preprocessing}"
.venv/bin/python scripts/measure_preprocessing_runtime.py \
    --data-dir data/raw \
    --cache-dir "${cache_root}" \
    --modality "${modality}" \
    --input-dim 600 \
    --preprocessing "${preprocessing}" \
    --output "${result_root}/${modality}.json"

echo "Saved measurement to ${result_root}/${modality}.json"
