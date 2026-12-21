#!/usr/bin/env python3
"""Extract test-set per-class error metrics from saved CNN/XGBoost predictions."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from spectroscopy_qml.mps_classifier.cnmr.data_loader import FUNCTIONAL_GROUPS


MODALITY_OUTPUTS = {
    "cnmr": "cnmr",
    "hnmr": "hnmr",
    "ir": "ir",
    "msms_neg": "neg_msms",
    "msms_pos": "pos_msms",
}
SEEDS = (41, 42, 43, 44, 45)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-root", type=Path, required=True)
    parser.add_argument("--xgb-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-missing-xgb",
        action="store_true",
        help="Skip absent XGBoost seeds while still requiring every CNN result.",
    )
    return parser.parse_args()


def load_pickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - trusted experiment artifact


def extract(model: str, modality: str, seed: int, path: Path) -> dict:
    payload = load_pickle(path)
    y_true = np.asarray(payload["tgt"], dtype=np.int8)
    y_pred = np.asarray(payload["pred"], dtype=np.int8)
    if y_true.shape != y_pred.shape or y_true.ndim != 2:
        raise ValueError(f"Invalid prediction shapes in {path}: {y_true.shape}, {y_pred.shape}")

    groups = list(FUNCTIONAL_GROUPS.keys())
    if y_true.shape[1] != len(groups):
        raise ValueError(f"Expected {len(groups)} labels in {path}, found {y_true.shape[1]}")

    true_positives = np.logical_and(y_true == 1, y_pred == 1).sum(axis=0)
    false_positives = np.logical_and(y_true == 0, y_pred == 1).sum(axis=0)
    false_negatives = np.logical_and(y_true == 1, y_pred == 0).sum(axis=0)
    return {
        "measurement": "saved_test_predictions_per_class",
        "model": model,
        "modality": modality,
        "seed": seed,
        "functional_groups": groups,
        "support_per_class": y_true.sum(axis=0).astype(int).tolist(),
        "f1_per_class": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        "precision_per_class": precision_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist(),
        "recall_per_class": recall_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist(),
        "true_positives_per_class": true_positives.astype(int).tolist(),
        "false_positives_per_class": false_positives.astype(int).tolist(),
        "false_negatives_per_class": false_negatives.astype(int).tolist(),
        "test_f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for modality, output_name in MODALITY_OUTPUTS.items():
        for seed in SEEDS:
            paths = {
                "cnn": args.cnn_root
                / modality
                / f"seed_{seed}"
                / "cnn"
                / output_name
                / "original"
                / "results.pickle",
                "xgboost": args.xgb_root
                / modality
                / f"seed_{seed}"
                / "xgboost"
                / output_name
                / "original"
                / "results.pickle",
            }
            for model, path in paths.items():
                if not path.exists():
                    if model == "xgboost" and args.allow_missing_xgb:
                        continue
                    raise FileNotFoundError(path)
                result = extract(model, modality, seed, path)
                output = args.output_dir / f"{modality}_seed_{seed}_{model}.json"
                output.write_text(json.dumps(result, indent=2) + "\n")
                count += 1
    print(f"Wrote {count} per-class metric files to {args.output_dir}")


if __name__ == "__main__":
    main()
