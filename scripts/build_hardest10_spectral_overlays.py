#!/usr/bin/env python3
"""Overlay raw and preprocessed mean spectra for both absolute hardest-10 sets."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "hardest10_spectral_overlays_20261127"
RAW_METRICS = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
PRE_METRICS = ROOT / "outputs/preprocessed_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
SPECTRA = ROOT / "outputs/hardest_functional_groups_comparison_20261122/mean_spectra_selected_hard_groups.npz"

MODALITIES = {
    "cnmr": ("13C-NMR", "ppm", (-20.0, 230.0), True),
    "hnmr": ("1H-NMR", "ppm", (-2.0, 10.0), True),
    "ir": ("IR", "cm$^{-1}$", (400.0, 4_000.0), False),
    "msms_neg": ("MS/MS(-)", "m/z", (0.0, 1_000.0), False),
    "msms_pos": ("MS/MS(+)", "m/z", (0.0, 1_000.0), False),
}


def scaled_shape(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low = np.nanmin(values)
    high = np.nanmax(values)
    if not np.isfinite(low) or not np.isfinite(high) or np.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def load_spectra() -> dict:
    archive = np.load(SPECTRA, allow_pickle=False)
    return {
        "groups": archive["selected_groups"].astype(str).tolist(),
        "counts": {modality: archive[f"count_{modality}"] for modality in MODALITIES},
        "means": {
            (modality, regime): archive[f"{modality}_{regime}"]
            for modality in MODALITIES
            for regime in ("raw", "preprocessed")
        },
    }


def build_rankings() -> pd.DataFrame:
    raw = pd.read_csv(RAW_METRICS)
    pre = pd.read_csv(PRE_METRICS)
    raw_mean = raw.groupby("functional_group")["f1"].mean().rename("raw_mean_f1")
    pre_mean = pre.groupby("functional_group")["f1"].mean().rename("preprocessed_mean_f1")
    scores = pd.concat([raw_mean, pre_mean], axis=1)
    scores["delta_f1"] = scores.preprocessed_mean_f1 - scores.raw_mean_f1
    rows = []
    for selection, sort_column in (
        ("Raw hardest 10", "raw_mean_f1"),
        ("Preprocessed hardest 10", "preprocessed_mean_f1"),
    ):
        for rank, (group, row) in enumerate(scores.nsmallest(10, sort_column).iterrows(), 1):
            rows.append(
                {
                    "selection": selection,
                    "rank": rank,
                    "functional_group": group,
                    "raw_mean_f1": row.raw_mean_f1,
                    "preprocessed_mean_f1": row.preprocessed_mean_f1,
                    "delta_f1": row.delta_f1,
                }
            )
    rankings = pd.DataFrame(rows)
    rankings.to_csv(OUT / "hardest10_rankings_all_four_models.csv", index=False)
    return rankings


def spectral_axis(modality: str, length: int) -> tuple[np.ndarray, str, bool]:
    _, unit, limits, reverse = MODALITIES[modality]
    return np.linspace(limits[0], limits[1], length), unit, reverse


def plot_page(selection: str, row: pd.Series, spectral: dict) -> plt.Figure:
    group = row.functional_group
    group_index = spectral["groups"].index(group)
    figure, axes = plt.subplots(3, 2, figsize=(13.2, 10.0), constrained_layout=True)
    axes = axes.ravel()
    for axis, (modality, details) in zip(axes, MODALITIES.items()):
        raw = spectral["means"][(modality, "raw")][group_index]
        processed = spectral["means"][(modality, "preprocessed")][group_index]
        raw_x, unit, reverse = spectral_axis(modality, len(raw))
        processed_x, _, _ = spectral_axis(modality, len(processed))
        axis.plot(raw_x, scaled_shape(raw), color="#1F4E79", lw=1.0, alpha=0.9, label="Raw mean")
        axis.plot(
            processed_x,
            scaled_shape(processed),
            color="#D55E00",
            lw=1.25,
            alpha=0.92,
            label="Full preprocessing (600 points)",
        )
        count = int(spectral["counts"][modality][group_index])
        axis.set_title(f"{details[0]} (n={count:,})", fontsize=10, fontweight="bold")
        axis.set_xlabel(unit)
        axis.set_ylabel("Scaled mean intensity")
        axis.set_ylim(-0.04, 1.04)
        axis.grid(alpha=0.22, linewidth=0.55)
        if reverse:
            axis.invert_xaxis()
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1].axis("off")
    axes[-1].text(
        0.04,
        0.94,
        "\n".join(
            [
                f"Selection: {selection}",
                f"Rank: {int(row['rank'])}",
                "",
                f"Raw mean test F1:          {row.raw_mean_f1:.3f}",
                f"Preprocessed mean test F1: {row.preprocessed_mean_f1:.3f}",
                f"Delta F1 (pre - raw):      {row.delta_f1:+.3f}",
                "",
                "F1 values are averaged across four models,",
                "five spectral modalities, and Seeds 41-45.",
                "",
                "Curves are independently min-max scaled",
                "for qualitative shape comparison only.",
                "Full pipeline: FIR -> Gaussian(2) -> sqrt -> SNV.",
            ]
        ),
        va="top",
        fontsize=10.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F5F5F5", "edgecolor": "#777777"},
    )
    figure.suptitle(
        f"{selection} - Rank {int(row['rank'])}: {group}\nRaw vs preprocessed mean spectra",
        fontsize=15,
        fontweight="bold",
    )
    return figure


def write_set(selection: str, rankings: pd.DataFrame, spectral: dict) -> None:
    slug = "raw_hardest10" if selection.startswith("Raw") else "preprocessed_hardest10"
    folder = OUT / slug
    folder.mkdir(parents=True, exist_ok=True)
    subset = rankings[rankings.selection == selection].sort_values("rank")
    missing = sorted(set(subset.functional_group) - set(spectral["groups"]))
    if missing:
        raise ValueError(f"Mean-spectra archive is missing: {missing}")
    pdf_path = OUT / f"{slug}_raw_vs_preprocessed_spectral_overlays.pdf"
    with PdfPages(pdf_path) as pdf:
        for row in subset.itertuples(index=False):
            series = pd.Series(row._asdict())
            figure = plot_page(selection, series, spectral)
            safe_name = row.functional_group.lower().replace(" ", "_").replace("/", "_")
            figure.savefig(folder / f"{int(row.rank):02d}_{safe_name}.png", dpi=220)
            pdf.savefig(figure)
            plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rankings = build_rankings()
    spectral = load_spectra()
    write_set("Raw hardest 10", rankings, spectral)
    write_set("Preprocessed hardest 10", rankings, spectral)
    print(f"Wrote hardest-10 spectral overlays to {OUT}")


if __name__ == "__main__":
    main()
