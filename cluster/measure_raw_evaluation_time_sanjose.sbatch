#!/usr/bin/env bash
# Time only test inference + metric calculation for raw MPS and TTN checkpoints.
# CNN already recorded exact final test inference time in its training log.
# Raw XGBoost checkpoints do not exist yet.
#SBATCH --job-name=evaltime-raw
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-49%3
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

models=(mps ttn)
modalities=(cnmr hnmr ir msms_neg msms_pos)
pair_index=$((SLURM_ARRAY_TASK_ID / 2))
model="${models[SLURM_ARRAY_TASK_ID % 2]}"
seed=$((41 + pair_index / 5))
modality="${modalities[pair_index % 5]}"

if [[ "${modality}" == "ir" ]]; then input_dim=1800; ttn_checkpoint=ttn_ir_best.pt; else input_dim=10000; ttn_checkpoint=ttn_cnmr_best.pt; fi
run_root="benchmark/preprocessing_training/raw_native_learning_curves/${modality}/seed_${seed}"
result_root="benchmark/evaluation_timing/raw/${RESULT_SET_ID:-${SLURM_ARRAY_JOB_ID}}"
work_dir="${result_root}/work/${modality}_seed_${seed}_${model}"
split_path="benchmark/preprocessing_training/shared_splits_600/${modality}_seed_${seed}.npz"
mkdir -p "${result_root}" "${work_dir}"

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

common=(--model-family "${model}" --modality "${modality}" --data-dir data/raw --output-dir "${work_dir}" --result-json "${result_root}/${modality}_seed_${seed}_${model}.json" --input-dim "${input_dim}" --seed "${seed}")
if [[ "${model}" == "mps" ]]; then
    .venv/bin/python scripts/measure_pytorch_evaluation_runtime.py "${common[@]}" \
        --model-path "${run_root}/mps/models/mps_model_best.pt" \
        --reference-metrics "${run_root}/mps/results/metrics.json"
else
    .venv/bin/python scripts/measure_pytorch_evaluation_runtime.py "${common[@]}" \
        --model-path "${run_root}/ttn/${ttn_checkpoint}" \
        --reference-metrics "${run_root}/ttn/metrics.json" \
        --run-config "${run_root}/ttn/run_config.json" \
        --thresholds "${run_root}/ttn/selected_thresholds.json" \
        --split-path "${split_path}"
fi
