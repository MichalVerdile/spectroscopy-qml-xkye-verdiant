#!/usr/bin/env bash
# Re-run raw/native XGBoost on Sanjose to obtain hardware-comparable fit and
# test-evaluation times. Learning-curve reconstruction is deliberately disabled.
# One array task covers one seed/modality combination (5 seeds x 5 modalities).
# Results are stored separately from the existing raw benchmark artifacts.
#SBATCH --job-name=raw-xgb-timing
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-24%5
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

requeue_before_timeout() {
    echo "Approaching the 24-hour limit; requeueing ${SLURM_JOB_ID}."
    scontrol requeue "${SLURM_JOB_ID}"
    exit 0
}
trap requeue_before_timeout USR1

seeds=(41 42 43 44 45)
modalities=(cnmr hnmr ir msms_pos msms_neg)
columns=(c_nmr_spectra h_nmr_spectra ir_spectra pos_msms neg_msms)
output_names=(cnmr hnmr ir pos_msms neg_msms)
input_dims=(10000 10000 1800 10000 10000)

task_id="${SLURM_ARRAY_TASK_ID}"
seed_index=$((task_id / ${#modalities[@]}))
modality_index=$((task_id % ${#modalities[@]}))
seed="${seeds[seed_index]}"
modality="${modalities[modality_index]}"
column="${columns[modality_index]}"
output_name="${output_names[modality_index]}"
input_dim="${input_dims[modality_index]}"

data_dir="${PWD}/data/raw"
split_path="${PWD}/benchmark/preprocessing_training/shared_splits_600/${modality}_seed_${seed}.npz"
output_root="${PWD}/benchmark/preprocessing_training/raw_native_xgboost_timing_sanjose"
base_out_path="${output_root}/${modality}/seed_${seed}/xgboost"
metrics_path="${base_out_path}/${output_name}/original/metrics.json"

if [[ ! -f "${split_path}" ]]; then
    echo "Missing shared split: ${split_path}" >&2
    exit 2
fi

mkdir -p "${base_out_path}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

if [[ -s "${metrics_path}" ]] && .venv/bin/python scripts/validate_benchmark_result.py \
    --metrics "${metrics_path}" \
    --model xgboost \
    --preprocessing none \
    --input-dim "${input_dim}" \
    --seed "${seed}" \
    --split-path "${split_path}"; then
    echo "Skipping completed timing run: ${metrics_path}"
    exit 0
fi

echo "Raw XGBoost timing: seed=${seed} modality=${modality} input_dim=${input_dim} node=${SLURMD_NODENAME}"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader

.venv/bin/python benchmark/xgb/scripts/run_xgb_baseline.py \
    --analytical_data "${data_dir}" \
    --base_out_path "${base_out_path}" \
    --columns "${column}" \
    --seed "${seed}" \
    --input_dim "${input_dim}" \
    --split_path "${split_path}" \
    --preprocessing none \
    --n-estimators 1000000 \
    --early-stopping-patience 15 \
    --device cuda \
    --n_jobs "${SLURM_CPUS_PER_TASK}" \
    --no_kfold \
    --no_log_learning_curve

echo "Completed raw XGBoost timing: seed=${seed} modality=${modality}"
