#!/usr/bin/env python3
"""Build a 10-page attribution atlas for MPS-favoured functional groups."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


GROUPS = [
    "Acid anhydride",
    "Acyl halide",
    "Azo compound",
    "Hydrazine",
    "Hydrazone",
    "Imine",
    "Phosphine",
    "Thial",
    "Thioamide",
    "Thiol",
]

MODALITIES = ["cnmr", "hnmr", "ir", "msms_neg", "msms_pos"]
MODALITY_LABELS = {
    "cnmr": r"$^{13}$C-NMR",
    "hnmr": r"$^1$H-NMR",
    "ir": "IR",
    "msms_neg": "MS/MS(-)",
    "msms_pos": "MS/MS(+)",
}
AXES = {
    "cnmr": (220.0, -20.0, "ppm"),
    "hnmr": (10.0, -2.0, "ppm"),
    "ir": (400.0, 4000.0, r"cm$^{-1}$"),
    "msms_neg": (0.0, 1000.0, "m/z"),
    "msms_pos": (0.0, 1000.0, "m/z"),
}
DIRECT_SELECTION = "MPS true positive / XGBoost false negative"


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def normalize_signed(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    scale = float(np.max(np.abs(values))) if values.size else 0.0
    return values / scale if scale > 0 else values


def normalize_spectrum(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    scale = float(np.max(np.abs(values))) if values.size else 0.0
    return values / scale if scale > 0 else values


def positive_distribution(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), 0.0)
    total = float(values.sum())
    return values / total if total > 0 else values


def attribution_metrics(mps: np.ndarray, xgb: np.ndarray) -> dict[str, float]:
    output: dict[str, float] = {}
    distributions = {
        "mps": positive_distribution(mps),
        "xgb": positive_distribution(xgb),
    }
    for name, probability in distributions.items():
        count = len(probability)
        if count == 0 or probability.sum() <= 0:
            output[f"{name}_top1_mass"] = math.nan
            output[f"{name}_support"] = math.nan
            continue
        top_count = max(1, int(np.ceil(count * 0.01)))
        output[f"{name}_top1_mass"] = float(
            np.partition(probability, -top_count)[-top_count:].sum()
        )
        nonzero = probability[probability > 0]
        entropy = -float(np.sum(nonzero * np.log(nonzero)))
        output[f"{name}_support"] = float(np.exp(entropy) / count)
    denominator = float(np.linalg.norm(distributions["mps"]) * np.linalg.norm(distributions["xgb"]))
    output["positive_cosine_overlap"] = (
        float(np.dot(distributions["mps"], distributions["xgb"]) / denominator)
        if denominator > 0
        else math.nan
    )
    return output


def load_group_modality(
    root: Path, group: str, modality: str
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str]]:
    spectra: list[np.ndarray] = []
    mps_values: list[np.ndarray] = []
    xgb_values: list[np.ndarray] = []
    direct_seeds = 0
    fallback_seeds = 0
    explained_total = 0
    positive_total = 0
    seed_metrics: list[dict[str, float]] = []

    for seed in range(41, 46):
        directory = root / modality / f"seed_{seed}"
        summary = pd.read_csv(directory / "summary.csv")
        row = summary.loc[summary["functional_group"] == group]
        if len(row) != 1:
            raise RuntimeError(f"Expected one summary row for {group}, {modality}, seed {seed}")
        record = row.iloc[0]
        if str(record["selection"]) == DIRECT_SELECTION:
            direct_seeds += 1
        else:
            fallback_seeds += 1
        explained_total += int(record["n_explained"])
        positive_total += int(record["n_positive_test"])

        arrays = np.load(directory / f"{slugify(group)}.npz")
        spectrum = normalize_spectrum(arrays["input_mean"])
        mps = normalize_signed(arrays["mps_mean"])
        xgb = normalize_signed(arrays["xgb_shap_mean"])
        spectra.append(spectrum)
        mps_values.append(mps)
        xgb_values.append(xgb)
        seed_metrics.append(attribution_metrics(mps, xgb))

    stacked = {
        "spectrum_mean": np.mean(spectra, axis=0),
        "spectrum_sd": np.std(spectra, axis=0, ddof=1),
        "mps_mean": np.mean(mps_values, axis=0),
        "mps_sd": np.std(mps_values, axis=0, ddof=1),
        "xgb_mean": np.mean(xgb_values, axis=0),
        "xgb_sd": np.std(xgb_values, axis=0, ddof=1),
    }
    metric_frame = pd.DataFrame(seed_metrics)
    metadata: dict[str, float | int | str] = {
        "functional_group": group,
        "modality": modality,
        "direct_contrast_seeds": direct_seeds,
        "fallback_seeds": fallback_seeds,
        "n_explained_total": explained_total,
        "n_explained_mean": explained_total / 5.0,
        "n_positive_test_mean": positive_total / 5.0,
    }
    for column in metric_frame.columns:
        metadata[f"{column}_mean"] = float(metric_frame[column].mean())
        metadata[f"{column}_sd"] = float(metric_frame[column].std(ddof=1))
    return stacked, metadata


def plot_mean_sd(
    axis: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    color: str,
    fill: str,
    signed: bool,
) -> None:
    axis.plot(x, mean, color=color, linewidth=0.9)
    axis.fill_between(x, mean - sd, mean + sd, color=fill, alpha=0.22, linewidth=0)
    if signed:
        axis.axhline(0, color="#333333", linewidth=0.45)
        axis.fill_between(x, 0, mean, where=mean >= 0, color=color, alpha=0.22)
        axis.fill_between(x, 0, mean, where=mean < 0, color="#B2182B", alpha=0.18)
        limit = max(float(np.max(np.abs(mean - sd))), float(np.max(np.abs(mean + sd))), 0.1)
        axis.set_ylim(-min(limit * 1.08, 1.5), min(limit * 1.08, 1.5))
    else:
        axis.fill_between(x, 0, mean, color=fill, alpha=0.28)
        upper = max(float(np.max(mean + sd)), 1.0)
        axis.set_ylim(-0.04, min(upper * 1.05, 1.6))


def make_group_page(root: Path, group: str, output: Path) -> list[dict[str, float | int | str]]:
    figure, axes = plt.subplots(5, 3, figsize=(16.0, 11.0), squeeze=False)
    rows: list[dict[str, float | int | str]] = []
    column_titles = [
        "Mean raw spectrum",
        "MPS sliding-window occlusion",
        "XGBoost TreeSHAP",
    ]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=12, fontweight="bold", pad=8)

    for row_index, modality in enumerate(MODALITIES):
        arrays, metadata = load_group_modality(root, group, modality)
        rows.append(metadata)
        start, stop, unit = AXES[modality]
        x = np.linspace(start, stop, len(arrays["spectrum_mean"]))

        plot_mean_sd(
            axes[row_index, 0],
            x,
            arrays["spectrum_mean"],
            arrays["spectrum_sd"],
            "#222222",
            "#A6A6A6",
            signed=False,
        )
        plot_mean_sd(
            axes[row_index, 1],
            x,
            arrays["mps_mean"],
            arrays["mps_sd"],
            "#2166AC",
            "#67A9CF",
            signed=True,
        )
        plot_mean_sd(
            axes[row_index, 2],
            x,
            arrays["xgb_mean"],
            arrays["xgb_sd"],
            "#D95F02",
            "#FDAE61",
            signed=True,
        )

        direct = int(metadata["direct_contrast_seeds"])
        fallback = int(metadata["fallback_seeds"])
        selection_label = (
            f"direct contrast: {direct}/5 seeds"
            if fallback == 0
            else f"direct: {direct}/5; all-positive fallback: {fallback}/5"
        )
        axes[row_index, 0].text(
            0.99,
            0.92,
            selection_label,
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="top",
            fontsize=7.2,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
        )
        axes[row_index, 0].set_ylabel(
            f"{MODALITY_LABELS[modality]}\nscaled input",
            fontsize=9,
        )
        axes[row_index, 1].set_ylabel("normalized relevance", fontsize=8)
        axes[row_index, 2].set_ylabel("normalized SHAP", fontsize=8)
        for column in range(3):
            axis = axes[row_index, column]
            axis.set_xlabel(unit, fontsize=8, labelpad=1)
            axis.tick_params(axis="both", labelsize=7)
            axis.grid(alpha=0.16, linewidth=0.6)
            axis.spines[["top", "right"]].set_visible(False)
            if modality in {"cnmr", "hnmr"}:
                axis.invert_xaxis()

    direct_total = sum(int(item["direct_contrast_seeds"]) for item in rows)
    figure.suptitle(
        f"{group}: raw MPS vs XGBoost attribution across five spectra",
        fontsize=17,
        fontweight="bold",
        y=0.982,
    )
    figure.text(
        0.5,
        0.947,
        f"Mean line +/- SD across Seeds 41-45 | direct MPS-TP / XGBoost-FN contrasts: {direct_total}/25 modality-seed pairs",
        ha="center",
        fontsize=9.5,
    )
    figure.text(
        0.5,
        0.014,
        "Each seed is normalized within method before aggregation. Occlusion and TreeSHAP magnitudes are not directly comparable; "
        "compare spectral location, breadth, sign, and seed stability. Shaded regions show between-seed SD.",
        ha="center",
        fontsize=8.1,
        color="#6A1B1A",
    )
    figure.subplots_adjust(left=0.075, right=0.988, top=0.915, bottom=0.065, hspace=0.72, wspace=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return rows


def build_pdf(images: list[Path], output: Path) -> None:
    pages = [Image.open(path).convert("RGB") for path in images]
    if not pages:
        raise RuntimeError("No atlas pages were generated")
    try:
        pages[0].save(
            output,
            "PDF",
            resolution=230.0,
            save_all=True,
            append_images=pages[1:],
        )
    finally:
        for page in pages:
            page.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("tmp/raw_mps_xgb_attribution_complete"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/pdf/mps_favoured_attribution_atlas"),
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=Path(
            "output/pdf/mps_xgboost_attribution_atlas_10_mps_favoured_functional_groups.pdf"
        ),
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    summary_rows: list[dict[str, float | int | str]] = []
    for rank, group in enumerate(GROUPS, start=1):
        image_path = args.output_dir / f"{rank:02d}_{slugify(group)}.png"
        summary_rows.extend(make_group_page(args.input_root, group, image_path))
        images.append(image_path)

    pd.DataFrame(summary_rows).to_csv(
        args.output_dir / "attribution_summary_by_group_and_modality.csv",
        index=False,
    )
    build_pdf(images, args.output_pdf)
    print(f"Created {len(images)} PNG pages and {args.output_pdf}")


if __name__ == "__main__":
    main()
