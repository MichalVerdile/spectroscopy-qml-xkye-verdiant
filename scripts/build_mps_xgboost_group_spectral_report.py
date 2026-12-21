#!/usr/bin/env python3
"""Compare MPS and XGBoost for the functional groups listed on the presentation slide."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from build_hardest_group_spectral_comparison import (
    MODALITIES,
    collect_mean_spectra,
    spectral_axis,
)
from build_functional_group_delta_heatmap import load_spectral_npz, scaled_shape


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "mps_xgboost_group_analysis"
PDF_PATH = ROOT / "output" / "pdf" / "mps_xgboost_all_listed_groups_spectral_analysis.pdf"
CACHE = OUTPUT / "mean_spectra_all_listed_groups.npz"
RAW_METRICS = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
PRE_METRICS = ROOT / "outputs/preprocessed_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"

MPS_LISTED = [
    "Acid anhydride",
    "Acyl halide",
    "Azo compound",
    "Hydrazine",
    "Hydrazone",
    "Imine",
    "Isocyanate",
    "Isothiocyanate",
    "Phosphine",
    "Thial",
    "Thioamide",
    "Thiol",
]
XGBOOST_LISTED = [
    "Alkane",
    "Amide",
    "Amine",
    "Arene",
    "Carbamate",
    "Ester",
    "Ether",
    "Haloalkane",
    "Nitrile",
    "Sulfide",
    "Sulfonamide",
    "Sulfonate",
    "Sulfone",
    "Sulfoxide",
]
SELECTED = MPS_LISTED + XGBOOST_LISTED
MODELS = ["MPS", "XGBoost"]
MODALITY_ORDER = list(MODALITIES)
MODALITY_SHORT = {
    "cnmr": "13C-NMR",
    "hnmr": "1H-NMR",
    "ir": "IR",
    "msms_neg": "MS/MS(-)",
    "msms_pos": "MS/MS(+)",
}


def aggregate_metrics(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(path)
    data = data[data["model"].isin(MODELS) & data["functional_group"].isin(SELECTED)].copy()
    summary = (
        data.groupby(["functional_group", "modality", "model"])
        .agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std"), support=("support", "mean"))
        .reset_index()
    )
    global_summary = (
        data.groupby(["functional_group", "model"])
        .agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std"), support=("support", "mean"))
        .reset_index()
    )
    return summary, global_summary


def metric_value(summary: pd.DataFrame, group: str, modality: str, model: str, column: str) -> float:
    row = summary[
        (summary.functional_group == group)
        & (summary.modality == modality)
        & (summary.model == model)
    ]
    if len(row) != 1:
        raise ValueError(f"Missing or duplicate metric for {group}/{modality}/{model}")
    return float(row.iloc[0][column])


def global_value(summary: pd.DataFrame, group: str, model: str, column: str) -> float:
    row = summary[(summary.functional_group == group) & (summary.model == model)]
    if len(row) != 1:
        raise ValueError(f"Missing or duplicate global metric for {group}/{model}")
    return float(row.iloc[0][column])


def draw_summary_heatmap(raw: pd.DataFrame, pre: pd.DataFrame) -> plt.Figure:
    columns = [("Raw", m) for m in MODALITY_ORDER] + [("Preprocessed", m) for m in MODALITY_ORDER]
    values = np.empty((len(SELECTED), len(columns)), dtype=float)
    for row_index, group in enumerate(SELECTED):
        for column_index, (regime, modality) in enumerate(columns):
            source = raw if regime == "Raw" else pre
            values[row_index, column_index] = (
                metric_value(source, group, modality, "MPS", "f1_mean")
                - metric_value(source, group, modality, "XGBoost", "f1_mean")
            )

    limit = max(0.05, float(np.nanmax(np.abs(values))))
    figure, axis = plt.subplots(figsize=(13.2, 10.0), constrained_layout=True)
    image = axis.imshow(
        values,
        aspect="auto",
        cmap="RdBu",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
    )
    labels = [f"Raw\n{MODALITY_SHORT[m]}" for m in MODALITY_ORDER] + [
        f"Pre\n{MODALITY_SHORT[m]}" for m in MODALITY_ORDER
    ]
    axis.set_xticks(range(len(labels)), labels, fontsize=9)
    axis.set_yticks(range(len(SELECTED)), SELECTED, fontsize=8)
    axis.axvline(4.5, color="black", linewidth=1.5)
    axis.axhline(len(MPS_LISTED) - 0.5, color="black", linewidth=1.5)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            color = "white" if abs(value) > limit * 0.55 else "black"
            axis.text(column, row, f"{value:+.2f}", ha="center", va="center", fontsize=6.5, color=color)
    axis.set_title(
        "MPS versus XGBoost by functional group and spectrum\n"
        "Delta F1 = MPS - XGBoost; positive values favor MPS",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    axis.set_ylabel("Functional group", fontweight="bold")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Delta test F1", fontweight="bold")
    axis.text(
        1.0,
        -0.08,
        "Top block: MPS-listed groups from the slide. Bottom block: XGBoost-listed groups. "
        "Values are means across Seeds 41-45.",
        transform=axis.transAxes,
        ha="right",
        fontsize=8,
    )
    return figure


def draw_group_page(
    group: str,
    listed_for: str,
    spectral: dict,
    raw: pd.DataFrame,
    pre: pd.DataFrame,
    raw_global: pd.DataFrame,
    pre_global: pd.DataFrame,
) -> plt.Figure:
    figure = plt.figure(figsize=(13.2, 11.3))
    grid = figure.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 1.0, 1.35])
    axes = [figure.add_subplot(grid[r, c]) for r, c in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]]
    summary_axis = figure.add_subplot(grid[2, 1])
    bar_axis = figure.add_subplot(grid[3, :])
    group_index = spectral["groups"].index(group)

    for axis, (modality, details) in zip(axes, MODALITIES.items()):
        raw_curve = spectral["means"][(modality, "raw")][group_index]
        pre_curve = spectral["means"][(modality, "preprocessed")][group_index]
        raw_x, unit, reverse = spectral_axis(modality, len(raw_curve))
        pre_x, _, _ = spectral_axis(modality, len(pre_curve))
        axis.plot(raw_x, scaled_shape(raw_curve), color="#1F4E79", lw=0.9, label="Raw mean")
        axis.plot(pre_x, scaled_shape(pre_curve), color="#D55E00", lw=1.2, label="Preprocessed mean")
        count = int(spectral["counts"][modality][group_index])
        axis.set_title(f"{details[0]} (n={count:,})", fontsize=9.5, fontweight="bold")
        axis.set_xlabel(unit, fontsize=8)
        axis.set_ylabel("Scaled mean intensity", fontsize=8)
        axis.set_ylim(-0.04, 1.04)
        axis.grid(alpha=0.2, linewidth=0.5)
        axis.tick_params(labelsize=7.5)
        if reverse:
            axis.invert_xaxis()
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=True)

    summary_axis.axis("off")
    raw_mps = global_value(raw_global, group, "MPS", "f1_mean")
    raw_xgb = global_value(raw_global, group, "XGBoost", "f1_mean")
    pre_mps = global_value(pre_global, group, "MPS", "f1_mean")
    pre_xgb = global_value(pre_global, group, "XGBoost", "f1_mean")
    support = global_value(raw_global, group, "MPS", "support")
    summary_lines = [
        f"Slide category: {listed_for}",
        f"Mean support: {support:,.0f}",
        "",
        "Mean test F1 across 5 spectra:",
        f"Raw MPS:      {raw_mps:.3f}",
        f"Raw XGBoost:  {raw_xgb:.3f}",
        f"Raw gap:      {raw_mps - raw_xgb:+.3f}",
        "",
        f"Pre MPS:      {pre_mps:.3f}",
        f"Pre XGBoost:  {pre_xgb:.3f}",
        f"Pre gap:      {pre_mps - pre_xgb:+.3f}",
        "",
        "Preprocessing effect:",
        f"MPS:          {pre_mps - raw_mps:+.3f}",
        f"XGBoost:      {pre_xgb - raw_xgb:+.3f}",
    ]
    summary_axis.text(
        0.04,
        0.98,
        "\n".join(summary_lines),
        va="top",
        family="monospace",
        fontsize=7.5,
        linespacing=0.94,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F4F6F7", "edgecolor": "#7F8C8D"},
    )

    x = np.arange(len(MODALITY_ORDER))
    width = 0.19
    series = [
        ("MPS raw", raw, "MPS", "#1F4E79", ""),
        ("XGBoost raw", raw, "XGBoost", "#D55E00", ""),
        ("MPS preprocessed", pre, "MPS", "#6BAED6", "//"),
        ("XGBoost preprocessed", pre, "XGBoost", "#FDAE6B", "//"),
    ]
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (label, source, model, color, hatch), offset in zip(series, offsets):
        values = [metric_value(source, group, modality, model, "f1_mean") for modality in MODALITY_ORDER]
        errors = [metric_value(source, group, modality, model, "f1_sd") for modality in MODALITY_ORDER]
        bar_axis.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            color=color,
            label=label,
            hatch=hatch,
            alpha=0.92,
            capsize=2,
            error_kw={"elinewidth": 0.7, "capthick": 0.7},
        )
    bar_axis.set_xticks(x, [MODALITY_SHORT[m] for m in MODALITY_ORDER])
    bar_axis.set_ylim(0, 1.02)
    bar_axis.set_ylabel("Test F1")
    bar_axis.set_title("MPS and XGBoost performance before and after preprocessing", fontsize=10, fontweight="bold")
    bar_axis.grid(axis="y", alpha=0.22)
    bar_axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=8)

    figure.suptitle(
        f"{group}: spectra and model performance",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.008,
        "Spectra are identical inputs for both models. Curves are independently min-max scaled for shape comparison; "
        "they are not model-attribution maps. Full preprocessing: FIR -> Gaussian (sigma=2) -> sqrt -> SNV.",
        ha="center",
        fontsize=7.8,
    )
    # Reserve a dedicated footer band for the legend and methodological note.
    # Constrained layout does not account reliably for figure-level text and
    # previously allowed both elements to overlap the modality labels.
    figure.subplots_adjust(left=0.065, right=0.985, top=0.91, bottom=0.135, hspace=0.55, wspace=0.12)
    return figure


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw, raw_global = aggregate_metrics(RAW_METRICS)
    pre, pre_global = aggregate_metrics(PRE_METRICS)
    if CACHE.exists():
        spectral = load_spectral_npz(CACHE)
    else:
        spectral = collect_mean_spectra(ROOT / "data" / "raw", SELECTED, OUTPUT)
        generated = OUTPUT / "mean_spectra_selected_hard_groups.npz"
        generated.replace(CACHE)

    with PdfPages(PDF_PATH) as pdf:
        figure = draw_summary_heatmap(raw, pre)
        pdf.savefig(figure)
        figure.savefig(OUTPUT / "00_mps_minus_xgboost_heatmap.png", dpi=240)
        plt.close(figure)

        for index, group in enumerate(SELECTED, 1):
            listed_for = "MPS" if group in MPS_LISTED else "XGBoost"
            figure = draw_group_page(group, listed_for, spectral, raw, pre, raw_global, pre_global)
            safe = group.lower().replace(" ", "_").replace("/", "_")
            figure.savefig(OUTPUT / f"{index:02d}_{safe}.png", dpi=210)
            pdf.savefig(figure)
            plt.close(figure)

    comparison = pd.concat(
        [
            raw.assign(regime="Raw"),
            pre.assign(regime="Preprocessed"),
        ],
        ignore_index=True,
    )
    comparison.to_csv(OUTPUT / "mps_xgboost_selected_groups_metrics.csv", index=False)
    print(PDF_PATH)


if __name__ == "__main__":
    main()
