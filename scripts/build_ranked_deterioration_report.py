#!/usr/bin/env python3
"""Create a ranked raw-vs-preprocessed spectral report for the ten largest F1 losses."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

MODELS = ("CNN", "XGBoost", "MPS", "TTN")
MODALITIES = {
    "cnmr": ("13C-NMR", "ppm", (-20.0, 230.0), True),
    "hnmr": ("1H-NMR", "ppm", (-2.0, 10.0), True),
    "ir": ("IR", "cm$^{-1}$", (400.0, 4_000.0), False),
    "msms_neg": ("MS/MS(-)", "m/z", (0.0, 1_000.0), False),
    "msms_pos": ("MS/MS(+)", "m/z", (0.0, 1_000.0), False),
}


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "functional_group_delta_heatmap_20261125"
OUTPUT = ROOT / "output" / "pdf"
PDF_PATH = OUTPUT / "deteriorated_functional_groups_ranked_all_spectra.pdf"
CSV_PATH = OUTPUT / "deteriorated_functional_groups_full_ranking.csv"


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


def scaled_shape(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = np.nanmin(values)
    high = np.nanmax(values)
    if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def spectral_axis(modality: str, length: int) -> tuple[np.ndarray, str, bool]:
    _, unit, limits, reverse = MODALITIES[modality]
    return np.linspace(limits[0], limits[1], length), unit, reverse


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
    lines = ["Mean test-set delta F1:", f"Overall: {mean_delta:+.3f}"]
    lines.extend(f"{model}: {model_deltas[model]:+.3f}" for model in MODELS)
    lines.extend(
        [
            "",
            "Curves are independently min-max scaled",
            "for shape comparison only.",
            "Full pipeline:",
            "FIR -> Gaussian (sigma=2) -> sqrt -> SNV.",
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
    return figure


def summary_page(top10: pd.DataFrame) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(13.2, 10.0), constrained_layout=True)
    axis.axis("off")
    figure.suptitle(
        "Functional groups with the largest test-F1 decrease after preprocessing",
        fontsize=18,
        fontweight="bold",
        y=0.975,
    )
    axis.text(
        0.5,
        0.935,
        "Ranked by mean delta F1 = F1 preprocessed - F1 raw\n"
        "Unweighted mean across CNN, XGBoost, MPS, TTN, five modalities, and Seeds 41-45",
        ha="center",
        va="top",
        fontsize=11,
        transform=axis.transAxes,
    )

    columns = ["Rank", "Functional group", "Overall", *MODELS]
    rows = []
    for rank, (_, row) in enumerate(top10.iterrows(), 1):
        rows.append(
            [
                rank,
                row["functional_group"],
                f'{row["mean_delta"]:+.3f}',
                *(f"{row[model]:+.3f}" for model in MODELS),
            ]
        )
    table = axis.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0.04, 0.24, 0.92, 0.62],
        colWidths=[0.07, 0.24, 0.12, 0.11, 0.13, 0.11, 0.11],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#D9D9D9")
        if row_index == 0:
            cell.set_facecolor("#233B50")
            cell.set_text_props(color="white", fontweight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#F2F5F7")
        if column_index == 1 and row_index > 0:
            cell.set_text_props(ha="left")

    axis.text(
        0.04,
        0.16,
        "Interpretation: more negative values indicate a larger loss after preprocessing. "
        "Positive model-specific values indicate an improvement for that model even when the overall mean decreased.",
        fontsize=10,
        va="top",
        wrap=True,
        transform=axis.transAxes,
    )
    axis.text(
        0.04,
        0.09,
        "The following pages show all five spectral modalities for the same selected group. "
        "Raw and preprocessed means are independently min-max scaled for qualitative shape comparison only.",
        fontsize=10,
        va="top",
        wrap=True,
        transform=axis.transAxes,
    )
    return figure


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    matrix = pd.read_csv(SOURCE / "functional_group_model_delta_f1.csv")
    matrix = matrix.sort_values("mean_delta", ascending=True, kind="stable").reset_index(drop=True)
    matrix.insert(0, "rank", np.arange(1, len(matrix) + 1))
    matrix.to_csv(CSV_PATH, index=False)

    top10 = matrix.head(10)
    spectral = load_spectral_npz(SOURCE / "mean_spectra_selected_hard_groups.npz")

    with PdfPages(PDF_PATH) as pdf:
        figure = summary_page(top10)
        pdf.savefig(figure)
        plt.close(figure)

        for rank, (_, row) in enumerate(top10.iterrows(), 1):
            group = row["functional_group"]
            group_index = spectral["groups"].index(group)
            figure = plot_overlay_page(
                group,
                spectral,
                group_index,
                row[list(MODELS)],
                float(row["mean_delta"]),
            )
            figure.suptitle(
                f"Rank {rank} of 10: {group}\n"
                f"Raw vs preprocessed mean spectra (overall delta F1 {row['mean_delta']:+.3f})",
                fontsize=15,
                fontweight="bold",
            )
            pdf.savefig(figure)
            plt.close(figure)

    print(PDF_PATH)
    print(CSV_PATH)


if __name__ == "__main__":
    main()
