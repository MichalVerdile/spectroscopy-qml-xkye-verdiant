#!/usr/bin/env python3
"""Recover metrics.json when CNN training finished before the JSON export step."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, required=True)
    parser.add_argument("--modality", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--input-dim", type=int, required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, required=True)
    parser.add_argument("--early-stopping-patience", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_path = args.run_dir / "results.pickle"
    curve_path = args.run_dir / "training_logs.csv"
    with result_path.open("rb") as handle:
        result = pickle.load(handle)
    curves = pd.read_csv(curve_path)
    epochs = curves.loc[curves["event"] == "epoch_finished"].copy()
    if epochs.empty:
        raise SystemExit(f"No epoch_finished rows in {curve_path}")
    val_losses = pd.to_numeric(epochs["val_loss"], errors="coerce")
    best_position = int(val_losses.to_numpy().argmin())
    reference = json.loads(args.reference_metrics.read_text())
    input_digest = reference.get("input_digest")
    if not isinstance(input_digest, str) or len(input_digest) != 64:
        raise SystemExit("Reference metrics do not contain a valid input digest")
    payload = {
        "model": "cnn",
        "architecture": args.architecture,
        "modality": args.modality,
        "seed": args.seed,
        "test_f1_micro": float(result["test_f1_micro"]),
        "test_f1_macro": float(result["test_f1_macro"]),
        "fit_seconds": float(result["fit_seconds"]),
        "fit_minutes": float(result["fit_minutes"]),
        "validation_predict_seconds": float(result["validation_predict_seconds"]),
        "test_predict_seconds": float(result["test_predict_seconds"]),
        "epochs_trained": int(len(epochs)),
        "best_epoch": int(epochs.iloc[best_position]["epoch"]),
        "best_val_loss": float(val_losses.iloc[best_position]),
        "split_path": str(args.split_path),
        "input_dim": args.input_dim,
        "input_digest": input_digest,
        "preprocessing": reference["preprocessing"],
        "preprocessing_effective": reference["preprocessing_effective"],
        "training_config": {
            "max_epochs": args.max_epochs,
            "early_stopping_patience": args.early_stopping_patience,
        },
        "recovered_after_export_error": True,
    }
    output = args.run_dir / "metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
