#!/usr/bin/env python3
"""Collect scores and timing from the 10 raw-NMR CNN k=11 reruns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SEEDS = (41, 42, 43, 44, 45)
MODALITIES = ("cnmr", "hnmr")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path(
            "benchmark/preprocessing_training/raw_native_cnn_k11_hierarchical"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    missing: list[Path] = []

    for modality in MODALITIES:
        for seed in SEEDS:
            metrics_path = (
                args.experiment_dir
                / modality
                / f"seed_{seed}"
                / "cnn"
                / modality
                / "original"
                / "metrics.json"
            )
            if not metrics_path.is_file():
                missing.append(metrics_path)
                continue

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "modality": modality,
                    "seed": seed,
                    "test_f1_micro": metrics["test_f1_micro"],
                    "test_f1_macro": metrics["test_f1_macro"],
                    "fit_seconds": metrics["fit_seconds"],
                    "fit_minutes": metrics["fit_minutes"],
                    "fit_hours": metrics["fit_seconds"] / 3600.0,
                    "epochs_trained": metrics["epochs_trained"],
                    "best_epoch": metrics["best_epoch"],
                    "test_predict_seconds": metrics["test_predict_seconds"],
                    "metrics_path": str(metrics_path),
                }
            )

    if not rows:
        raise SystemExit(
            f"No completed runs found below {args.experiment_dir.resolve()}"
        )

    runs = pd.DataFrame(rows).sort_values(["modality", "seed"])
    summary = (
        runs.groupby("modality", as_index=False)
        .agg(
            completed_runs=("seed", "count"),
            micro_f1_mean=("test_f1_micro", "mean"),
            micro_f1_sd=("test_f1_micro", "std"),
            macro_f1_mean=("test_f1_macro", "mean"),
            macro_f1_sd=("test_f1_macro", "std"),
            fit_minutes_mean=("fit_minutes", "mean"),
            fit_minutes_sd=("fit_minutes", "std"),
            fit_hours_total=("fit_hours", "sum"),
            epochs_mean=("epochs_trained", "mean"),
            epochs_sd=("epochs_trained", "std"),
        )
        .sort_values("modality")
    )

    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.experiment_dir / "run_summary.csv"
    summary_path = args.experiment_dir / "modality_summary.csv"
    runs.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nCompleted runs")
    print(
        runs[
            [
                "modality",
                "seed",
                "test_f1_micro",
                "test_f1_macro",
                "fit_minutes",
                "epochs_trained",
                "best_epoch",
            ]
        ].to_string(index=False)
    )
    print("\nMean ± sample SD across Seeds 41–45")
    print(summary.to_string(index=False))
    print(f"\nWrote {runs_path}")
    print(f"Wrote {summary_path}")

    if missing:
        print(f"\nWarning: {len(missing)} of 10 runs are still missing.")


if __name__ == "__main__":
    main()
