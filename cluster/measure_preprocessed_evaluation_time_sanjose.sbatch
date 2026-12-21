#!/usr/bin/env bash
# Time only test inference + metric calculation for preprocessed MPS and TTN checkpoints.
# CNN and XGBoost already recorded their final test inference times in training logs.
#SBATCH --job-name=evaltime-prep
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --array=0-4%2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

repo="/cluster/home/xkye/spectroscopy-qml-ablation-further-study"
central_repo="/cluster/home/xkye/spectroscopy-qml-xkye-verdiant"
cd "${repo}"
mkdir -p "${central_repo}/logs"

modalities=(cnmr hnmr ir msms_neg msms_pos)
modality="${modalities[SLURM_ARRAY_TASK_ID]}"

if [[ "${modality}" == "ir" ]]; then ttn_checkpoint=ttn_ir_best.pt; else ttn_checkpoint=ttn_cnmr_best.pt; fi
result_root="${central_repo}/benchmark/evaluation_timing/preprocessed/${RESULT_SET_ID:-${SLURM_ARRAY_JOB_ID}}"
mkdir -p "${result_root}"

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

for seed in 41 42 43 44 45; do
    run_root="benchmark/preprocessing_training/dim_600/fir_gaussian_sqrt_snv/${modality}/seed_${seed}"
    split_path="benchmark/preprocessing_training/shared_splits_600/${modality}_seed_${seed}.npz"
    for model in mps ttn; do
        work_dir="${result_root}/work/${modality}_seed_${seed}_${model}"
        mkdir -p "${work_dir}"
        common=(--model-family "${model}" --modality "${modality}" --data-dir data/raw --output-dir "${work_dir}" --result-json "${result_root}/${modality}_seed_${seed}_${model}.json" --input-dim 600 --seed "${seed}")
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
    done
done
