#!/usr/bin/env bash
# Full raw attribution analysis: five modalities x Seeds 41--45.
#SBATCH --job-name=attr-full
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=fresko,sanjose
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --array=0-24%3
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs outputs/raw_mps_xgb_attribution

modalities=(cnmr hnmr ir msms_neg msms_pos)
seed=$((41 + SLURM_ARRAY_TASK_ID / 5))
modality="${modalities[SLURM_ARRAY_TASK_ID % 5]}"
run_root="benchmark/preprocessing_training/raw_native_learning_curves/${modality}/seed_${seed}"
booster_dir="benchmark/attribution_models/raw_xgb/${modality}/seed_${seed}"
output_dir="outputs/raw_mps_xgb_attribution/${modality}/seed_${seed}"

if [[ -s "${output_dir}/summary.csv" ]] && [[ $(find "${output_dir}" -maxdepth 1 -name '*.png' | wc -l) -eq 26 ]]; then
  echo "Already complete: ${modality} Seed ${seed}"
  exit 0
fi

if [[ $(find "${booster_dir}" -maxdepth 1 -name 'label_*.ubj' | wc -l) -ne 26 ]]; then
  echo "Expected 26 staged XGBoost boosters in ${booster_dir}" >&2
  exit 2
fi

mkdir -p "${output_dir}"
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python scripts/compute_raw_mps_xgb_attributions.py \
  --modality "${modality}" \
  --seed "${seed}" \
  --mps-checkpoint "${run_root}/mps/models/mps_model_best.pt" \
  --xgb-booster-dir "${booster_dir}" \
  --data-dir data/raw \
  --output-dir "${output_dir}" \
  --max-samples 16 \
  --windows 60 \
  --window-overlap 0.5 \
  --occlusion-window-batch 2
