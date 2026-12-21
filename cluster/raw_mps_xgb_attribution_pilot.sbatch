#!/usr/bin/env bash
# Raw MPS occlusion versus XGBoost TreeSHAP pilot: 13C-NMR, Seed 41.
#SBATCH --job-name=attr-mps-xgb
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=fresko,sanjose
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs outputs/raw_mps_xgb_attribution/pilot_cnmr_seed41

export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python scripts/compute_raw_mps_xgb_attributions.py \
  --modality cnmr \
  --seed 41 \
  --mps-checkpoint benchmark/preprocessing_training/raw_native_learning_curves/cnmr/seed_41/mps/models/mps_model_best.pt \
  --xgb-booster-dir benchmark/attribution_models/raw_xgb/cnmr/seed_41 \
  --data-dir data/raw \
  --output-dir outputs/raw_mps_xgb_attribution/pilot_cnmr_seed41 \
  --max-samples 16 \
  --windows 60 \
  --window-overlap 0.5 \
  --occlusion-window-batch 2
