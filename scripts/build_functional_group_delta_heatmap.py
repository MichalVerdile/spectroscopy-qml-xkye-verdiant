#!/usr/bin/env python3
"""Build F1-delta heatmaps and raw-vs-preprocessed spectral overlays.

The ranking metric is the mean per-class test F1 across modalities and Seeds 41--45.
Spectral overlays show the mean spectrum of every molecule containing the selected
functional group. Each mean curve is min-max scaled only for visual shape comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from build_hardest_group_spectral_comparison import (
    MODALITIES,
    PREPROCESSING,
    collect_mean_spectra,
    spectral_axis,
)

MODELS = ("CNN", "XGBoost", "MPS", "TTN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-metrics", type=Path, required=True)
    parser.add_argument("--preprocessed-metrics", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-spectra", type=Path)
    return parser.parse_args()


def build_delta_table(raw: pd.DataFrame, preprocessed: pd.DataFrame) -> pd.DataFrame:
    keys = ["modality", "model", "seed", "functional_group"]
    raw_values = raw[keys + ["f1"]].rename(columns={"f1": "f1_raw"})
    pre_values = preprocessed[keys + ["f1"]].rename(columns={"f1": "f1_preprocessed"})
    paired = raw_values.merge(pre_values, on=keys, validate="one_to_one")
    paired["delta_f1"] = paired["f1_preprocessed"] - paired["f1_raw"]
    return paired


def global_matrix(paired: pd.DataFrame) -> pd.DataFrame:
    matrix = paired.pivot_table(
        index="functional_group", columns="model", values="delta_f1", aggfunc="mean"
    )
    matrix = matrix.reindex(columns=MODELS)
    matrix["mean_delta"] = matrix.mean(axis=1)
    return matrix.sort_values("mean_delta")


def symmetric_limit(values: np.ndarray) -> float:
    limit = float(np.nanmax(np.abs(values)))
    return max(0.05, np.ceil(limit * 20.0) / 20.0)


def draw_heatmap(matrix: pd.DataFrame, output_dir: Path) -> None:
    values = matrix[list(MODELS)].to_numpy()
    limit = symmetric_limit(values)
    figure, axis = plt.subplots(figsize=(9.6, 13.4), constrained_layout=True)
    image = axis.imshow(
        values,
        aspect="auto",
        cmap="RdBu",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
    )
    axis.set_xticks(range(len(MODELS)), MODELS, fontsize=11, fontweight="bold")
    axis.set_yticks(range(len(matrix)), matrix.index, fontsize=8.5)
    axis.set_xlabel("Model", fontweight="bold")
    axis.set_ylabel("Functional group (sorted by mean ΔF1)", fontweight="bold")
    axis.set_title(
        "Effect of preprocessing on functional-group recognition\n"
        "ΔF1 = F1 preprocessed − F1 raw (mean across 5 modalities and Seeds 41–45)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            color = "white" if abs(value) > limit * 0.55 else "black"
            axis.text(column, row, f"{value:+.2f}", ha="center", va="center", fontsize=7.2, color=color)
    for row, label in enumerate(axis.get_yticklabels()):
        if row < 10:
            label.set_fontweight("bold")
            label.set_color("#9A1B1B")
    axis.axhline(9.5, color="black", linewidth=1.3)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
    colorbar.set_label("ΔF1 (negative = worse after preprocessing)", fontweight="bold")
    axis.text(
        0.0,
        -0.045,
        "Bold red labels: ten largest mean F1 decreases. Test-set per-class F1; unweighted mean.",
        transform=axis.transAxes,
        fontsize=8.5,
    )
    figure.savefig(output_dir / "functional_group_model_delta_f1_heatmap.png", dpi=260)
    figure.savefig(output_dir / "functional_group_model_delta_f1_heatmap.pdf")
    plt.close(figure)


def draw_modality_heatmaps(paired: pd.DataFrame, output_dir: Path) -> None:
    matrices: dict[str, pd.DataFrame] = {}
    for modality, block in paired.groupby("modality"):
        matrices[modality] = block.pivot_table(
            index="functional_group", columns="model", values="delta_f1", aggfunc="mean"
        ).reindex(columns=MODELS)
    order = global_matrix(paired).index
    all_values = np.concatenate([matrix.to_numpy().ravel() for matrix in matrices.values()])
    limit = symmetric_limit(all_values)
    figure, axes = plt.subplots(1, 5, figsize=(18, 12.5), sharey=True, constrained_layout=True)
    image = None
    for axis, (modality, matrix) in zip(axes, sorted(matrices.items())):
        matrix = matrix.reindex(order)
        image = axis.imshow(
            matrix.to_numpy(),
            aspect="auto",
            cmap="RdBu",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        )
        axis.set_xticks(range(len(MODELS)), MODELS, rotation=45, ha="right", fontsize=8)
        axis.set_title(MODALITIES[modality][0], fontweight="bold")
        axis.axhline(9.5, color="black", linewidth=1.0)
    axes[0].set_yticks(range(len(order)), order, fontsize=7.5)
    axes[0].set_ylabel("Functional group (global order)", fontweight="bold")
    figure.suptitle("ΔF1 by spectrum (mean across Seeds 41–45)", fontsize=15, fontweight="bold")
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, location="bottom", shrink=0.55, pad=0.04)
    colorbar.set_label("ΔF1 = F1 preprocessed − F1 raw", fontweight="bold")
    figure.savefig(output_dir / "functional_group_model_delta_f1_by_modality.png", dpi=240)
    figure.savefig(output_dir / "functional_group_model_delta_f1_by_modality.pdf")
    plt.close(figure)


def scaled_shape(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = np.nanmin(values)
    high = np.nanmax(values)
    if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def load_spectral_npz(path: Path) -> dict:
    archive = np.load(path, allow_pickle=False)
    groups = archive["selected_groups"].astype(str).tolist()
    means = {}
    counts = {}
    for modality in MODALITIES:
        counts[modality] = archive[f"count_{modality}"]
        for regime in ("raw", "preprocessed"):
            means[(modality, regime)] = archive[f"{modality}_{regime}"]
    return {"groups": groups, "means": means, "counts": counts}


def plot_overlay_page(
    group: str,
    spectral: dict,
    group_index: int,
    model_deltas: pd.Series,
    mean_delta: float,
) -> plt.Figure:
    figure, axes = plt.subplots(3, 2, figsize=(13.2, 10.0), constrained_layout=True)
    axes = axes.ravel()
    for axis, (modality, details) in zip(axes, MODALITIES.items()):
        raw = spectral["means"][(modality, "raw")][group_index]
        processed = spectral["means"][(modality, "preprocessed")][group_index]
        raw_x, unit, reverse = spectral_axis(modality, len(raw))
        processed_x, _, _ = spectral_axis(modality, len(processed))
        axis.plot(raw_x, scaled_shape(raw), color="#1F4E79", lw=1.0, alpha=0.90, label="Raw mean")
        axis.plot(
            processed_x,
            scaled_shape(processed),
            color="#D55E00",
            lw=1.25,
            alpha=0.92,
            label="Full preprocessing (600 points)",
        )
        count = int(spectral["counts"][modality][group_index])
        axis.set_title(f"{details[0]} (n={count:,})", fontweight="bold", fontsize=10)
        axis.set_xlabel(unit)
        axis.set_ylabel("Scaled mean intensity")
        axis.set_ylim(-0.04, 1.04)
        axis.grid(alpha=0.22, linewidth=0.55)
        if reverse:
            axis.invert_xaxis()
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1].axis("off")
    lines = ["Mean test-set ΔF1:", f"Overall: {mean_delta:+.3f}"]
    lines.extend(f"{model}: {model_deltas[model]:+.3f}" for model in MODELS)
    lines.extend(
        [
            "",
            "Curves are independently min–max scaled",
            "for shape comparison only.",
            "The orange curve is the complete pipeline:",
            "FIR → Gaussian (σ=2) → sqrt → SNV.",
        ]
    )
    axes[-1].text(
        0.04,
        0.94,
        "\n".join(lines),
        va="top",
        fontsize=11,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F5F5F5", "edgecolor": "#777777"},
    )
    figure.suptitle(
        f"Raw vs preprocessed mean spectra — {group}", fontsize=15, fontweight="bold"
    )
    return figure


def draw_spectral_overlays(
    matrix: pd.DataFrame, spectral: dict, output_dir: Path
) -> None:
    folder = output_dir / "top10_spectral_overlays"
    folder.mkdir(exist_ok=True)
    top10 = matrix.head(10)
    with PdfPages(output_dir / "top10_deteriorated_groups_raw_vs_preprocessed_spectra.pdf") as pdf:
        for rank, (group, row) in enumerate(top10.iterrows(), 1):
            group_index = spectral["groups"].index(group)
            figure = plot_overlay_page(
                group,
                spectral,
                group_index,
                row[list(MODELS)],
                float(row["mean_delta"]),
            )
            safe_name = group.lower().replace(" ", "_").replace("/", "_")
            figure.savefig(folder / f"{rank:02d}_{safe_name}.png", dpi=220)
            pdf.savefig(figure)
            plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.raw_metrics)
    preprocessed = pd.read_csv(args.preprocessed_metrics)
    paired = build_delta_table(raw, preprocessed)
    matrix = global_matrix(paired)

    paired.to_csv(args.output_dir / "paired_per_class_f1_raw_preprocessed.csv", index=False)
    matrix.to_csv(args.output_dir / "functional_group_model_delta_f1.csv")
    top10 = matrix.head(10).reset_index()
    top10.to_csv(args.output_dir / "top10_mean_f1_decreases.csv", index=False)
    draw_heatmap(matrix, args.output_dir)
    draw_modality_heatmaps(paired, args.output_dir)

    selected_groups = top10["functional_group"].tolist()
    if args.reuse_spectra and args.reuse_spectra.exists():
        spectral = load_spectral_npz(args.reuse_spectra)
        missing = sorted(set(selected_groups) - set(spectral["groups"]))
        if missing:
            raise ValueError(f"Reusable spectra are missing selected groups: {missing}")
    else:
        spectral = collect_mean_spectra(args.data_dir, selected_groups, args.output_dir)
    draw_spectral_overlays(matrix, spectral, args.output_dir)

    (args.output_dir / "method.json").write_text(
        json.dumps(
            {
                "metric": "Test-set per-class F1",
                "delta": "F1_preprocessed - F1_raw",
                "aggregation": "Unweighted mean across five modalities and Seeds 41-45",
                "models": list(MODELS),
                "preprocessing": PREPROCESSING.spec,
                "top10_selection": "Ten most negative mean deltas across all four models",
                "spectra": "Mean across every valid molecule containing each functional group",
                "overlay_scaling": "Each displayed mean curve independently min-max scaled to [0,1]",
                "selected_groups": selected_groups,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote delta heatmaps and spectral overlays to {args.output_dir}")


if __name__ == "__main__":
    main()
