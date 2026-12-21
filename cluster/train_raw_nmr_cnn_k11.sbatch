#!/usr/bin/env bash
# Re-run the raw/native-width CNN for 13C-NMR and 1H-NMR with a feature
# extractor adapted to 10,000 points. All spectral Conv1D layers use kernel 11.
# Training and evaluation settings match the earlier raw-native CNN runs.

#SBATCH --job-name=raw-nmr-cnn-k11
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-9%5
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

seeds=(41 42 43 44 45)
modalities=(cnmr hnmr)
task_id="${SLURM_ARRAY_TASK_ID}"
task_count=$(( ${#seeds[@]} * ${#modalities[@]} ))

if [[ ! "$task_id" =~ ^[0-9]+$ ]] || (( task_id >= task_count )); then
    echo "Invalid SLURM_ARRAY_TASK_ID=${task_id}; expected 0-$((task_count - 1))." >&2
    exit 2
fi

seed_index=$((task_id / ${#modalities[@]}))
modality_index=$((task_id % ${#modalities[@]}))
seed="${seeds[seed_index]}"
modality="${modalities[modality_index]}"

case "$modality" in
    cnmr)
        column="c_nmr_spectra"
        baseline_output_dir="cnmr"
        ;;
    hnmr)
        column="h_nmr_spectra"
        baseline_output_dir="hnmr"
        ;;
    *)
        echo "Unsupported modality: $modality" >&2
        exit 2
        ;;
esac

python="${PYTHON:-.venv/bin/python}"
storage_repo="${RAW_STORAGE_REPO:-$PWD}"
data_dir="${RAW_DATA_DIR:-$storage_repo/data/raw}"
experiment_dir="${RAW_CNN_K11_EXPERIMENT_DIR:-$storage_repo/benchmark/preprocessing_training/raw_native_cnn_k11_hierarchical}"
split_dir="${RAW_SPLIT_DIR:-$storage_repo/benchmark/preprocessing_training/shared_splits_600}"
split_path="${split_dir}/${modality}_seed_${seed}.npz"
run_dir="${experiment_dir}/${modality}/seed_${seed}/cnn"

input_dim=10000
preprocessing="none"
architecture="raw_hierarchical_k11"
epochs=1000000
patience=15
fixed_threshold=0.5

mkdir -p logs "$run_dir" "$split_dir"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Reuse the exact molecule indices from the earlier benchmark. The split
# artifact depends on labels and seed, not on the later input representation.
if [[ ! -f "$split_path" ]]; then
    "$python" scripts/create_multilabel_split.py \
        --data-dir "$data_dir" \
        --modality "$modality" \
        --input-dim 600 \
        --seed "$seed" \
        --output "$split_path"
fi

metrics_path="$run_dir/$baseline_output_dir/original/metrics.json"
curve_path="$run_dir/$baseline_output_dir/original/training_logs.csv"

valid_result() {
    [[ -s "$metrics_path" && -s "$curve_path" ]] || return 1
    "$python" scripts/validate_benchmark_result.py \
        --metrics "$metrics_path" \
        --model cnn \
        --preprocessing "$preprocessing" \
        --input-dim "$input_dim" \
        --seed "$seed" \
        --split-path "$split_path" \
        --max-epochs "$epochs" \
        --early-stopping-patience "$patience" || return 1
    "$python" - "$metrics_path" "$architecture" <<'PY'
import json
import sys

metrics = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if metrics.get("architecture") == sys.argv[2] else 1)
PY
}

if valid_result; then
    echo "Skipping completed run: $metrics_path"
    exit 0
fi

echo "Raw NMR CNN rerun: modality=$modality seed=$seed input_dim=$input_dim"
echo "architecture=$architecture preprocessing=$preprocessing threshold=$fixed_threshold"
echo "epochs=$epochs patience=$patience split=$split_path"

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

echo "Completed: modality=$modality seed=$seed"
