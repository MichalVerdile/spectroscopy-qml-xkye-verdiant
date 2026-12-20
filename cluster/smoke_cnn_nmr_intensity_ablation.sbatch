#!/usr/bin/env bash
#SBATCH --job-name=smoke-nmr-intensity
#SBATCH --account=init
#SBATCH --partition=gpu_top
#SBATCH --nodes=1
#SBATCH --nodelist=sanjose
#SBATCH --gres=gpu:h100pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

.venv/bin/python - <<'PY'
import gc
import os
import numpy as np
import tensorflow as tf
from benchmark.cnn.scripts.run_cnn_jung_baseline import build_cnn_model
from spectroscopy_qml.benchmarking.preprocessing import parse_preprocessing, preprocess_spectra

assert tf.config.list_physical_devices("GPU")
rng = np.random.default_rng(41)
batch_size = int(os.environ.get("CNN_SMOKE_BATCH_SIZE", "4"))
raw = rng.random((batch_size, 10_000), dtype=np.float32)
targets = rng.integers(0, 2, size=(batch_size, 37)).astype(np.float32)
compile_options = {"jit_compile": False} if os.environ.get("CNN_DISABLE_XLA") == "1" else {}
for spec, length, architecture in (
    ("resample=fir,repr=sqrt", 600, "original"),
    ("resample=fir,norm=snv", 600, "original"),
    ("resample=linear,repr=sqrt,norm=snv", 10000, "raw_hierarchical_k11"),
):
    if length != 600 and os.environ.get("CNN_SMOKE_600_ONLY") == "1":
        continue
    data = preprocess_spectra(raw, parse_preprocessing(spec), length)
    assert data.shape == (batch_size, length) and np.isfinite(data).all()
    if "norm=snv" in spec:
        assert np.allclose(data.mean(axis=1), 0, atol=1e-5)
        assert np.allclose(data.std(axis=1), 1, atol=1e-5)
    model = build_cnn_model(length, 37, architecture)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-4), loss="binary_crossentropy", **compile_options)
    loss = model.train_on_batch(data[..., None], targets)
    assert np.isfinite(loss)
    print("SMOKE_OK", spec, length, architecture, model.count_params(), float(loss), flush=True)
    del model
    tf.keras.backend.clear_session()
    gc.collect()
PY
