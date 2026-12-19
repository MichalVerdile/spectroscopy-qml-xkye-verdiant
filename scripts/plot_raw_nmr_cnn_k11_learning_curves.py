#!/usr/bin/env python3
"""Create the same native-axis learning-curve views used for the earlier runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SEEDS = (41, 42, 43, 44, 45)
MODALITIES = (("cnmr", "13C-NMR"), ("hnmr", "1H-NMR"))
TRAIN_COLOR = "#0072B2"
VALIDATION_COLOR = "#D55E00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path(
            "benchmark/preprocessing_training/raw_native_cnn_k11_hierarchical"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <experiment-dir>/learning_curve_package",
    )
    parser.add_argument(
        "--title-regime",
        default="raw/native CNN k=11",
        help="Description inserted into plot titles.",
    )
    return parser.parse_args()


def curve_path(experiment_dir: Path, modality: str, seed: int) -> Path:
    return (
        experiment_dir
        / modality
        / f"seed_{seed}"
        / "cnn"
        / modality
        / "original"
        / "training_logs.csv"
    )


def load_curve(experiment_dir: Path, modality: str, seed: int) -> pd.DataFrame:
    path = curve_path(experiment_dir, modality, seed)
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    frame = frame.loc[frame["event"] == "epoch_finished"].copy()
    columns = [
        "epoch",
        "train_f1_micro",
        "train_f1_macro",
        "val_f1_micro",
        "val_f1_macro",
    ]
    frame = frame[columns].dropna().sort_values("epoch").drop_duplicates("epoch")
    if frame.empty:
        raise RuntimeError(f"Empty CNN learning curve: {modality}, seed {seed}")
    return frame


def common_epoch_stack(
    curves: list[pd.DataFrame], column: str
) -> tuple[np.ndarray, np.ndarray]:
    common = set(curves[0]["epoch"].astype(float))
    for frame in curves[1:]:
        common &= set(frame["epoch"].astype(float))
    x = np.array(sorted(common), dtype=float)
    if not len(x):
        raise RuntimeError("No common epochs across Seeds 41–45")
    arrays = []
    for frame in curves:
        indexed = frame.set_index(frame["epoch"].astype(float))
        arrays.append(indexed.loc[x, column].to_numpy(float))
    return x, np.vstack(arrays)


def style_axis(axis: plt.Axes) -> None:
    axis.set_ylim(0, 1)
    axis.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.85)
    axis.spines[["top", "right"]].set_visible(False)


def mean_sd_band(
    axis: plt.Axes, x: np.ndarray, values: np.ndarray, label: str, color: str
) -> None:
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    axis.plot(x, mean, color=color, linewidth=1.8, label=label)
    axis.fill_between(
        x,
        np.clip(mean - sd, 0, 1),
        np.clip(mean + sd, 0, 1),
        color=color,
        alpha=0.16,
        linewidth=0,
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_main_figure(
    experiment_dir: Path, output_dir: Path, modality: str, label: str, title_regime: str
) -> None:
    curves = [load_curve(experiment_dir, modality, seed) for seed in SEEDS]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.7), sharex=True, sharey=True)
    for axis, metric in zip(axes, ("micro", "macro")):
        for split, color, split_label in (
            ("train", TRAIN_COLOR, "Train"),
            ("val", VALIDATION_COLOR, "Validation"),
        ):
            x, stack = common_epoch_stack(curves, f"{split}_f1_{metric}")
            mean_sd_band(axis, x, stack, split_label, color)
        style_axis(axis)
        axis.set_ylabel(f"{metric.capitalize()}-F1")
    axes[-1].set_xlabel("Epoch")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        f"{label} {title_regime} learning curves — mean ± SD over Seeds 41–45",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "Native epoch axis; shaded regions show ±1 sample standard deviation across five seeds.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.09, top=0.89, hspace=0.20)
    save_figure(fig, output_dir / "01_main_native_axes" / f"main_{modality}_native_axes")


def create_individual_figure(
    experiment_dir: Path,
    output_dir: Path,
    modality: str,
    label: str,
    seed: int,
    title_regime: str,
) -> None:
    frame = load_curve(experiment_dir, modality, seed)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.5), sharex=True, sharey=True)
    for axis, metric in zip(axes, ("micro", "macro")):
        axis.plot(
            frame["epoch"],
            frame[f"train_f1_{metric}"],
            color=TRAIN_COLOR,
            linewidth=1.7,
            label="Train",
        )
        axis.plot(
            frame["epoch"],
            frame[f"val_f1_{metric}"],
            color=VALIDATION_COLOR,
            linewidth=1.7,
            label="Validation",
        )
        style_axis(axis)
        axis.set_ylabel(f"{metric.capitalize()}-F1")
    axes[-1].set_xlabel("Epoch")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.suptitle(
        f"{label} {title_regime} individual learning curves — Seed {seed}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.08, top=0.89, hspace=0.20)
    save_figure(
        fig,
        output_dir
        / "04_appendix_individual_seeds"
        / f"seed_{seed}"
        / f"{modality}_seed_{seed}_individual",
    )


def create_normalized_figure(
    experiment_dir: Path,
    output_dir: Path,
    modality: str,
    label: str,
    seed: int,
    title_regime: str,
) -> None:
    frame = load_curve(experiment_dir, modality, seed)
    minimum, maximum = frame["epoch"].min(), frame["epoch"].max()
    progress = (
        np.zeros(len(frame))
        if maximum == minimum
        else (frame["epoch"] - minimum) / (maximum - minimum) * 100.0
    )
    panels = (
        ("train_f1_micro", "Train Micro-F1"),
        ("train_f1_macro", "Train Macro-F1"),
        ("val_f1_micro", "Validation Micro-F1"),
        ("val_f1_macro", "Validation Macro-F1"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.7), sharey=True)
    for axis, (metric, title) in zip(axes, panels):
        color = TRAIN_COLOR if metric.startswith("train") else VALIDATION_COLOR
        axis.plot(progress, frame[metric], color=color, linewidth=1.8)
        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.set_xlim(0, 100)
        axis.set_xlabel("Normalized training progress (%)")
        style_axis(axis)
    axes[0].set_ylabel("F1 score")
    fig.suptitle(
        f"QUALITATIVE ONLY — {label} {title_regime}, Seed {seed}",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        0.02,
        "Normalized progress compares curve shape, not epochs, wall-clock time, or computational cost.",
        ha="center",
        fontsize=9,
        color="#8B0000",
    )
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.16, top=0.82, wspace=0.16)
    save_figure(
        fig,
        output_dir
        / "05_supplement_normalized_qualitative"
        / f"seed_{seed}"
        / f"{modality}_seed_{seed}_normalized_qualitative",
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.experiment_dir / "learning_curve_package"
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )
    for modality, label in MODALITIES:
        missing = [
            curve_path(args.experiment_dir, modality, seed)
            for seed in SEEDS
            if not curve_path(args.experiment_dir, modality, seed).is_file()
        ]
        if missing:
            print(f"Skipping {modality}: {len(missing)} of 5 seed logs are missing")
            continue
        create_main_figure(
            args.experiment_dir, output_dir, modality, label, args.title_regime
        )
        for seed in SEEDS:
            create_individual_figure(
                args.experiment_dir,
                output_dir,
                modality,
                label,
                seed,
                args.title_regime,
            )
            create_normalized_figure(
                args.experiment_dir,
                output_dir,
                modality,
                label,
                seed,
                args.title_regime,
            )
        print(f"Created matching learning-curve package for {modality}")


if __name__ == "__main__":
    main()
