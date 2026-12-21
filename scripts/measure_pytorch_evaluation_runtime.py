#!/usr/bin/env python3
"""Time test inference plus metric calculation for an existing MPS or TTN checkpoint."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


class TestEvaluationComplete(RuntimeError):
    def __init__(self, results: dict, elapsed_seconds: float):
        super().__init__("test evaluation completed")
        self.results = results
        self.elapsed_seconds = elapsed_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-family", choices=("mps", "ttn"), required=True)
    parser.add_argument(
        "--modality",
        choices=("cnmr", "hnmr", "ir", "msms_pos", "msms_neg"),
        required=True,
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, required=True)
    parser.add_argument("--input-dim", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-config", type=Path)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--split-path", type=Path)
    return parser.parse_args()


def warm_up(model, dataloader, device) -> None:
    spectra, _ = next(iter(dataloader))
    spectra = spectra.to(device)
    model.eval()
    with torch.no_grad():
        model(spectra)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.result_json.parent.mkdir(parents=True, exist_ok=True)

    if args.model_family == "mps":
        module_name = f"spectroscopy_qml.mps_classifier.{args.modality}.evaluate"
    else:
        module_name = f"spectroscopy_qml.tree_tensor_network.{args.modality}.evaluate"
    module = importlib.import_module(module_name)

    # The C-NMR evaluation module currently imports the H-NMR helper/model.
    # Training uses the modality-specific C-NMR implementations, so restore
    # those here before rebuilding the checkpoint for a faithful re-evaluation.
    if args.model_family == "ttn" and args.modality == "cnmr":
        data_module = importlib.import_module(
            "spectroscopy_qml.tree_tensor_network.cnmr.helpers.data_loader"
        )
        evaluation_helpers = importlib.import_module(
            "spectroscopy_qml.tree_tensor_network.cnmr.helpers.evaluation_helpers"
        )
        model_module = importlib.import_module(
            "spectroscopy_qml.tree_tensor_network.cnmr.model"
        )
        module.load_cnmr_data = data_module.load_cnmr_data
        module.resolve_cache_path = evaluation_helpers.resolve_cache_path
        module.TTNCnmrClassifier10_2 = model_module.TTNCnmrClassifier10_2
    original_evaluate = module.evaluate_model

    def timed_test_evaluate(model, dataloader, device, thresholds=None):
        warm_up(model, dataloader, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        results = original_evaluate(model, dataloader, device, thresholds=thresholds)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        raise TestEvaluationComplete(results, elapsed)

    module.evaluate_model = timed_test_evaluate
    started_at = datetime.now(timezone.utc)

    try:
        if args.model_family == "mps":
            module.DATA_CONFIG.target_length = args.input_dim
            module.DATA_CONFIG.max_files = None
            module.DATA_CONFIG.apply_snv = False
            module.DATA_CONFIG.apply_savgol = False
            module.TRAINING_CONFIG.random_seed = args.seed
            cli_args = [
                "--model_path", str(args.model_path),
                "--data_dir", str(args.data_dir),
                "--output_dir", str(args.output_dir),
                "--bootstrap-iterations", "0",
            ]
        else:
            if args.run_config is None or args.thresholds is None or args.split_path is None:
                raise ValueError("TTN evaluation requires run config, thresholds, and split path")
            copied_config = args.output_dir / "run_config.json"
            shutil.copy2(args.run_config, copied_config)
            cli_args = [
                "--model_path", str(args.model_path),
                "--data_dir", str(args.data_dir),
                "--output_dir", str(args.output_dir),
                "--run_config_path", str(copied_config),
                "--thresholds_path", str(args.thresholds),
                "--split_path", str(args.split_path),
                "--device", "cuda",
            ]
            # IR's evaluator has no bootstrap CLI option.  The other TTN
            # evaluators accept zero to skip confidence-interval resampling.
            if args.modality != "ir":
                cli_args.extend(["--bootstrap-iterations", "0"])
        module.main.main(args=cli_args, standalone_mode=False)
        raise RuntimeError("evaluation command returned without evaluating the test set")
    except TestEvaluationComplete as completed:
        results = completed.results
        elapsed_seconds = completed.elapsed_seconds

    metrics = results["metrics"]
    reference = json.loads(args.reference_metrics.read_text())
    reference_micro = float(reference["test_f1_micro"])
    reference_macro = float(reference["test_f1_macro"])
    measured_micro = float(metrics["f1_micro"])
    measured_macro = float(metrics["f1_macro"])
    # GPU kernels can differ by a few last decimal places across devices even
    # when the checkpoint, split, and thresholds are identical.  A 1e-3
    # tolerance still catches material metric mismatches while accepting that
    # harmless floating-point variation.
    tolerance = 1e-3
    payload = {
        "measurement": "warmed_test_inference_plus_metrics",
        "model": args.model_family,
        "modality": args.modality,
        "seed": args.seed,
        "input_dim": args.input_dim,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_minutes": elapsed_seconds / 60.0,
        "test_f1_micro": measured_micro,
        "test_f1_macro": measured_macro,
        "reference_test_f1_micro": reference_micro,
        "reference_test_f1_macro": reference_macro,
        "reference_match_tolerance": tolerance,
        "functional_groups": list(module.FUNCTIONAL_GROUPS.keys()),
        "support_per_class": results["y_true"].sum(axis=0).astype(int).tolist(),
        "f1_per_class": results["f1_per_class"].astype(float).tolist(),
        "precision_per_class": results["precision_per_class"].astype(float).tolist(),
        "recall_per_class": results["recall_per_class"].astype(float).tolist(),
        "true_positives_per_class": results["true_positives_per_class"].astype(int).tolist(),
        "false_positives_per_class": results["false_positives_per_class"].astype(int).tolist(),
        "false_negatives_per_class": results["false_negatives_per_class"].astype(int).tolist(),
        "matches_reference": (
            abs(measured_micro - reference_micro) <= tolerance
            and abs(measured_macro - reference_macro) <= tolerance
        ),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_load_excluded": True,
        "data_load_excluded": True,
        "output_write_excluded": True,
        "warmup_batch_excluded": True,
    }
    temporary = args.result_json.with_suffix(args.result_json.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.result_json)
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["matches_reference"]:
        raise RuntimeError("re-evaluated F1 scores do not match the saved reference metrics")


if __name__ == "__main__":
    main()
