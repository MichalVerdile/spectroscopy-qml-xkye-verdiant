#!/usr/bin/env bash
# Depth ablation at fixed downsampling: D8 and D12, two NMR modalities,
# Seeds 41--45. Only the number of kernel-11 Conv1D layers changes.

#SBATCH --job-name=raw-nmr-depth
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-19%4
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

requeue_before_timeout() {
    echo "Approaching the 24-hour limit; requeueing ${SLURM_JOB_ID}."
    scontrol requeue "${SLURM_JOB_ID}"
    exit 0
}
trap requeue_before_timeout USR1

depths=(d8 d12)
seeds=(41 42 43 44 45)
modalities=(cnmr hnmr)
task_id="${SLURM_ARRAY_TASK_ID}"

modality_index=$((task_id % 2))
seed_index=$(((task_id / 2) % 5))
depth_index=$((task_id / 10))

depth="${depths[depth_index]}"
seed="${seeds[seed_index]}"
modality="${modalities[modality_index]}"
architecture="raw_hierarchical_k11_${depth}"

case "$modality" in
    cnmr) column="c_nmr_spectra"; baseline_output_dir="cnmr" ;;
    hnmr) column="h_nmr_spectra"; baseline_output_dir="hnmr" ;;
    *) echo "Unsupported modality: $modality" >&2; exit 2 ;;
esac

python="${PYTHON:-.venv/bin/python}"
storage_repo="${RAW_STORAGE_REPO:-$PWD}"
data_dir="${RAW_DATA_DIR:-$storage_repo/data/raw}"
experiment_root="${RAW_CNN_DEPTH_EXPERIMENT_ROOT:-$storage_repo/benchmark/preprocessing_training}"
experiment_dir="${experiment_root}/raw_native_cnn_k11_${depth}"
split_path="${RAW_SPLIT_DIR:-$storage_repo/benchmark/preprocessing_training/shared_splits_600}/${modality}_seed_${seed}.npz"
run_dir="${experiment_dir}/${modality}/seed_${seed}/cnn"

input_dim=10000
preprocessing="none"
epochs=1000000
patience=15

mkdir -p logs "$run_dir"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

metrics_path="$run_dir/$baseline_output_dir/original/metrics.json"
curve_path="$run_dir/$baseline_output_dir/original/training_logs.csv"

valid_result() {
    [[ -s "$metrics_path" && -s "$curve_path" ]] || return 1
    "$python" scripts/validate_benchmark_result.py \
        --metrics "$metrics_path" --model cnn --preprocessing "$preprocessing" \
        --input-dim "$input_dim" --seed "$seed" --split-path "$split_path" \
        --max-epochs "$epochs" --early-stopping-patience "$patience" || return 1
    "$python" - "$metrics_path" "$architecture" <<'PY'
import json, sys
metrics = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if metrics.get("architecture") == sys.argv[2] else 1)
PY
}

if valid_result; then
    echo "Skipping completed run: $metrics_path"
    exit 0
fi

echo "Depth ablation: depth=$depth modality=$modality seed=$seed architecture=$architecture"
"$python" benchmark/cnn/scripts/run_cnn_jung_baseline.py \
    --analytical_data "$data_dir" \
    --base_out_path "$run_dir" \
    --columns "$column" \
    --seed "$seed" \
    --input_dim "$input_dim" \
    --split_path "$split_path" \
    --preprocessing "$preprocessing" \
    --architecture "$architecture" \
    --epochs "$epochs" \
    --early-stopping-patience "$patience" \
    --no_kfold

echo "Completed: depth=$depth modality=$modality seed=$seed"
