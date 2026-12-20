#!/usr/bin/env python3
"""Measure CNN robustness to signed, equal-relative-axis shifts at inference."""

import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from spectroscopy_qml.benchmarking.preprocessing import array_digest
from spectroscopy_qml.benchmarking.splits import load_split_artifact


REFERENCE_SHIFTS = (0, -1, 1, -2, 2, -4, 4, -8, 8)
RAW_ARCHITECTURES = {
    "raw_cnn": "raw_native_learning_curves",
    "raw_d8": "raw_native_cnn_k11_d8",
    "raw_d12": "raw_native_cnn_k11_d12",
}


def shift_spectra(x, shift):
    """Shift on the existing sampling grid, extending the edge without wraparound."""
    if shift == 0:
        return x
    if abs(shift) >= x.shape[1]:
        raise ValueError("Shift must be smaller than the spectrum length")
    shifted = np.empty_like(x)
    if shift > 0:
        shifted[:, shift:] = x[:, :-shift]
        shifted[:, :shift] = x[:, :1]
    else:
        shifted[:, :shift] = x[:, -shift:]
        shifted[:, shift:] = x[:, -1:]
    return shifted


def run_path(root, modality, seed):
    return root / modality / f"seed_{seed}" / "cnn" / modality / "original"


def find_training_inputs(repository, modality, width, digest):
    """Require the same cached input digest as the trained checkpoint."""
    candidates = sorted((repository / "data/cache/preprocessed").glob(
        f"shared_{modality}_len{width}_*.npz"
    ))
    for candidate in candidates:
        print(f"Checking input cache: {candidate}", flush=True)
        with np.load(candidate, allow_pickle=False) as archive:
            x = archive["X"]
            y = archive["y"]
        if array_digest(x) == digest:
            return x, y, candidate
        del x, y
        gc.collect()
    raise RuntimeError(f"No cached inputs match training digest {digest} for {modality}")


def score(y, predictions):
    return {
        "micro_f1": float(f1_score(y, predictions, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "per_class_f1": f1_score(y, predictions, average=None, zero_division=0).tolist(),
    }


def evaluate_model(tf, x, y, run, modality, architecture, seed, output, smoke=False):
    metrics = json.loads((run / "metrics.json").read_text())
    with (run / "results.pickle").open("rb") as handle:
        reference = pickle.load(handle)
    reference_targets = np.asarray(reference["tgt"])
    reference_predictions = np.asarray(reference["pred"])
    if not np.array_equal(reference_targets, y):
        raise ValueError(f"Stored test labels disagree with selected split: {run}")
    if smoke:
        x, y, reference_predictions = x[:256], y[:256], reference_predictions[:256]
    model = tf.keras.models.load_model(run / f"{modality}_model.keras", compile=False)
    width = x.shape[1]
    if tuple(model.input_shape[1:]) != (width, 1):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")

    @tf.function(input_signature=[tf.TensorSpec((None, width, 1), tf.float32)])
    def predict(batch):
        return model(batch, training=False)

    def predict_shift(shift, original_predict):
        if original_predict:
            # Match the training script's Keras prediction path and default batch size.
            # This changes inference numerics only; weights and decision threshold are fixed.
            shifted = shift_spectra(x, shift).astype(np.float32, copy=False)
            return (model.predict(shifted[..., None], batch_size=32, verbose=0) > 0.5).astype(np.uint8)
        predictions = np.empty(y.shape, dtype=np.uint8)
        for start in range(0, len(x), 128):
            stop = min(start + 128, len(x))
            batch = shift_spectra(x[start:stop], shift).astype(np.float32, copy=False)
            predictions[start:stop] = predict(batch[..., None]).numpy() > 0.5
        return predictions

    def reference_check(predictions, values):
        agreement = float(np.mean(predictions == reference_predictions))
        differences = {} if smoke else {
            metric: values[f"{metric}_f1"] - metrics[f"test_f1_{metric}"]
            for metric in ("micro", "macro")
        }
        matches = agreement >= 0.999 and all(abs(v) <= 0.001 for v in differences.values())
        return matches, agreement, differences

    results = []
    baseline = None
    baseline_predictions = None
    original_predict = False
    shifts = (0, -1, 1) if smoke else REFERENCE_SHIFTS
    for reference_shift in shifts:
        shift = round(reference_shift * (width - 1) / 599)
        started = time.perf_counter()
        predictions = predict_shift(shift, original_predict)
        values = score(y, predictions)
        if reference_shift == 0:
            matches, reference_agreement, differences = reference_check(predictions, values)
            if not matches:
                print(f"Zero-shift fast inference differs from training reference: agreement={reference_agreement:.8f}, F1 differences={differences}. Retrying original prediction path.", flush=True)
                original_predict = True
                model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-4), loss="binary_crossentropy")
                predictions = predict_shift(shift, original_predict)
                values = score(y, predictions)
                matches, reference_agreement, differences = reference_check(predictions, values)
            if not matches:
                raise RuntimeError(f"Zero-shift original prediction does not reproduce {run}: agreement={reference_agreement:.8f}, F1 differences={differences}")
            baseline = values.copy()
            baseline_predictions = predictions.copy()
        values.update({
            "reference_shift_600": reference_shift,
            "shift_bins": shift,
            "relative_shift_percent": 100 * shift / (width - 1),
            "delta_micro_f1": values["micro_f1"] - baseline["micro_f1"],
            "delta_macro_f1": values["macro_f1"] - baseline["macro_f1"],
            "prediction_agreement_with_unshifted": float(np.mean(predictions == baseline_predictions)),
            "seconds": time.perf_counter() - started,
        })
        results.append(values)
        print(f"{architecture} {modality} seed={seed} shift={shift:+d} "
              f"micro={values['micro_f1']:.4f} macro={values['macro_f1']:.4f}", flush=True)
    payload = {
        "architecture": architecture, "modality": modality, "seed": seed,
        "input_width": width, "checkpoint": str(run), "n_test": len(y),
        "test_support": y.sum(axis=0).tolist(), "shifts": results,
        "zero_shift_reference_agreement": reference_agreement,
        "inference_method": "keras_predict_batch32" if original_predict else "tf_function_batch128",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(output)
    del predict, model
    tf.keras.backend.clear_session()
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", choices=("cnmr", "hnmr"), required=True)
    parser.add_argument("--representation", choices=("raw", "preprocessed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import tensorflow as tf
    tf.config.optimizer.set_jit(False)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("GPU unavailable")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    repo = Path.cwd()
    storage = repo / "benchmark/preprocessing_training"
    if args.representation == "raw":
        data_repo, width = repo, 10000
        roots = {name: storage / folder for name, folder in RAW_ARCHITECTURES.items()}
    else:
        data_repo, width = repo.parent / "spectroscopy-qml-ablation-further-study", 600
        roots = {"preprocessed_cnn": data_repo / "benchmark/preprocessing_training/dim_600/fir_gaussian_sqrt_snv"}
    seeds = (41,) if args.smoke else range(41, 46)
    pending = []
    digests = set()
    for architecture, root in roots.items():
        for seed in seeds:
            run = run_path(root, args.modality, seed)
            metrics = json.loads((run / "metrics.json").read_text())
            digests.add(metrics["input_digest"])
            output = args.output / f"{args.modality}_{architecture}_seed_{seed}.json"
            if output.exists():
                saved = json.loads(output.read_text())
                expected_shifts = (0, -1, 1) if args.smoke else REFERENCE_SHIFTS
                if [row["reference_shift_600"] for row in saved["shifts"]] == list(expected_shifts):
                    continue
            pending.append((architecture, seed, run, output))
    if not pending:
        print("All selected experiments already complete")
        return
    if len(digests) != 1:
        raise RuntimeError(f"Inconsistent trained input digests: {digests}")
    x, y, cache = find_training_inputs(data_repo, args.modality, width, digests.pop())
    print(f"Using verified training cache: {cache}, shape={x.shape}", flush=True)
    for seed in seeds:
        indices = load_split_artifact(storage / "shared_splits_600" / f"{args.modality}_seed_{seed}.npz", y, seed)["test"]
        test_x, test_y = x[indices], y[indices]
        for architecture, run_seed, run, output in pending:
            if run_seed == seed:
                evaluate_model(tf, test_x, test_y, run, args.modality, architecture, seed, output, args.smoke)
        del test_x, test_y


if __name__ == "__main__":
    main()
