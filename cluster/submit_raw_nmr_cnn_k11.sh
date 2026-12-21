#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

train_job_id="$(sbatch --parsable cluster/train_raw_nmr_cnn_k11.sbatch)"
finalize_job_id="$(
    sbatch --parsable \
        --dependency="afterok:${train_job_id}" \
        cluster/finalize_raw_nmr_cnn_k11.sbatch
)"

echo "Training array submitted: ${train_job_id}"
echo "Dependent summary/plot job submitted: ${finalize_job_id}"
