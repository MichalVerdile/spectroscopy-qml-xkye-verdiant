#!/usr/bin/env bash
#SBATCH --job-name=smoke-ppctrl
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

.venv/bin/python - <<'PY'
import numpy as np

from benchmark.cnn.scripts.run_cnn_jung_baseline import build_cnn_model
from spectroscopy_qml.benchmarking.preprocessing import (
    canonical_spec,
    parse_preprocessing,
    preprocess_spectra,
)

rng = np.random.default_rng(41)
raw = rng.random((4, 10_000), dtype=np.float32)
processed = {}
for spec in ("resample=fir", "resample=fir,repr=sqrt,norm=snv"):
    output = preprocess_spectra(raw, parse_preprocessing(spec), 600)
    assert output.shape == (4, 600)
    assert np.isfinite(output).all()
    processed[spec] = output
    print(
        "PREPROCESSING_OK",
        canonical_spec(spec),
        output.shape,
        float(output.mean()),
        float(output.std()),
    )

model = build_cnn_model(600, 37, "original")
model.compile(optimizer="adam", loss="binary_crossentropy")
targets = rng.integers(0, 2, size=(4, 37)).astype(np.float32)
loss = model.train_on_batch(processed["resample=fir"][..., None], targets)
assert np.isfinite(loss)
print("CNN_SMOKE_OK", model.count_params(), float(loss))
PY
