#!/usr/bin/env bash
# CNN controls for the C-NMR/H-NMR raw-versus-preprocessing analysis.
#
# Array tasks 0--19 cover the original controls, 20--39 isolate sqrt and SNV,
# and 40--49 apply sqrt + SNV to native-width D4. Completed results are validated and
# skipped, which makes this job safe to requeue or resubmit.
#SBATCH --job-name=cnn-nmr-ppctrl
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-19%4
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs benchmark/preprocessing_training/dim_600

requeue_before_timeout() {
    echo "Approaching the 24-hour limit; requeueing ${SLURM_JOB_ID}."
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap requeue_before_timeout USR1

task_id="${SLURM_ARRAY_TASK_ID}"
if [[ ! "$task_id" =~ ^[0-9]+$ ]] || (( task_id < 0 || task_id >= 50 )); then
    echo "Invalid SLURM_ARRAY_TASK_ID=${task_id}; expected 0--49." >&2
    exit 2
fi

seeds=(41 42 43 44 45)
modalities=(cnmr hnmr)
config_index=$((task_id / 10))
within_config=$((task_id % 10))
seed_index=$((within_config / 2))
modality_index=$((within_config % 2))
seed="${seeds[seed_index]}"
modality="${modalities[modality_index]}"

input_dim=600
architecture=original
case "$config_index" in
    0)
        config_name="fir"
        preprocessing="resample=fir"
        ;;
    1)
        config_name="fir_sqrt_snv"
        preprocessing="resample=fir,repr=sqrt,norm=snv"
        ;;
    2)
        config_name="fir_sqrt"
        preprocessing="resample=fir,repr=sqrt"
        ;;
    3)
        config_name="fir_snv"
        preprocessing="resample=fir,norm=snv"
        ;;
    4)
        config_name="raw_native_cnn_k11_sqrt_snv"
        preprocessing="resample=linear,repr=sqrt,norm=snv"
        input_dim=10000
        architecture=raw_hierarchical_k11
        ;;
    *)
        echo "Unsupported config index ${config_index}." >&2
        exit 2
        ;;
esac

case "$modality" in
    cnmr) column="c_nmr_spectra"; baseline_output_dir="cnmr" ;;
    hnmr) column="h_nmr_spectra"; baseline_output_dir="hnmr" ;;
esac

python="${PYTHON:-.venv/bin/python}"
data_dir="${DATA_DIR:-$PWD/data/raw}"
split_path="${SPLIT_DIR:-$PWD/benchmark/preprocessing_training/shared_splits_600}/${modality}_seed_${seed}.npz"
experiment_dir="${EXPERIMENT_ROOT:-$PWD/benchmark/preprocessing_training/dim_600}/${config_name}"
if (( input_dim == 10000 )); then
    experiment_dir="${NATIVE_EXPERIMENT_ROOT:-$PWD/benchmark/preprocessing_training}/${config_name}"
fi
output_dir="${experiment_dir}/${modality}/seed_${seed}/cnn"
metrics_path="${output_dir}/${baseline_output_dir}/original/metrics.json"
curve_path="${output_dir}/${baseline_output_dir}/original/training_logs.csv"
epochs=1000000
patience=15

mkdir -p "$output_dir"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

if [[ ! -s "$split_path" ]]; then
    echo "Missing shared split: $split_path" >&2
    exit 2
fi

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
    "$python" -c 'import json, sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("architecture", "original") == sys.argv[2] else 1)' "$metrics_path" "$architecture"
}

if valid_result; then
    echo "Skipping completed compatible result: $metrics_path"
    exit 0
fi

echo "CNN NMR preprocessing control: config=${config_name} modality=${modality} seed=${seed}"
echo "Preprocessing: ${preprocessing}; input_dim=${input_dim}; architecture=${architecture}"
nvidia-smi --query-gpu=name,uuid --format=csv,noheader

# Slurm can assign an H100 whose memory is already occupied. Check the actual
# CUDA-visible device before allocating the 10,000-point training dataset.
if [[ -n "${CNN_MIN_GPU_FREE_GIB:-}" ]]; then
    gpu_free_bytes=$("$python" -c 'import torch; print(torch.cuda.mem_get_info()[0])')
    required_bytes=$((CNN_MIN_GPU_FREE_GIB * 1024 * 1024 * 1024))
    if (( gpu_free_bytes < required_bytes )); then
        echo "Assigned GPU has only $((gpu_free_bytes / 1024 / 1024)) MiB free; need ${CNN_MIN_GPU_FREE_GIB} GiB. Requeueing before loading data."
        # Keep the unsuitable slot occupied briefly, allowing another pending
        # task to acquire a different GPU rather than immediately reclaiming it.
        sleep 90
        scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
        exit 0
    fi
fi

"$python" benchmark/cnn/scripts/run_cnn_jung_baseline.py \
    --analytical_data "$data_dir" \
    --base_out_path "$output_dir" \
    --columns "$column" \
    --seed "$seed" \
    --input_dim "$input_dim" \
    --split_path "$split_path" \
    --preprocessing "$preprocessing" \
    --architecture "$architecture" \
    --epochs "$epochs" \
    --early-stopping-patience "$patience" \
    --no_kfold

valid_result

echo "Completed: config=${config_name} modality=${modality} seed=${seed}"
