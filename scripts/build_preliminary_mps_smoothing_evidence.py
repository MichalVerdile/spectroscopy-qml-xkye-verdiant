#!/usr/bin/env python3
"""Build a preliminary, data-backed MPS/XGBoost and preprocessing evidence figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MPS_GROUPS = {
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
}


def normalized_positive(values: np.ndarray) -> np.ndarray:
    values = np.maximum(np.asarray(values, dtype=float), 0.0)
    peak = values.max(initial=0.0)
    return values / peak if peak > 0 else values


def attribution_metrics(root: Path) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for path in sorted(root.glob("*/seed_*/*.npz")):
        summary = pd.read_csv(path.parent / "summary.csv")
        slug = path.stem
        match = summary[
            summary["functional_group"].str.lower().str.replace(" ", "_", regex=False)
            == slug
        ]
        if match.empty:
            continue
        group = str(match.iloc[0]["functional_group"])
        if group not in MPS_GROUPS:
            continue
        arrays = np.load(path)
        record: dict[str, float | str | int] = {
            "modality": path.parent.parent.name,
            "seed": int(path.parent.name.split("_")[-1]),
            "functional_group": group,
        }
        for model, key in (("mps", "mps_mean"), ("xgb", "xgb_shap_mean")):
            importance = np.maximum(arrays[key].astype(float), 0.0)
            mass = importance.sum()
            if mass <= 0:
                record[f"{model}_top1"] = np.nan
                record[f"{model}_support"] = np.nan
                continue
            probability = importance / mass
            count = len(probability)
            top_count = max(1, int(np.ceil(0.01 * count)))
            record[f"{model}_top1"] = float(
                np.partition(probability, -top_count)[-top_count:].sum()
            )
            nonzero = probability[probability > 0]
            entropy = -float(np.sum(nonzero * np.log(nonzero)))
            record[f"{model}_support"] = float(np.exp(entropy) / count)
        rows.append(record)
    return pd.DataFrame(rows)


def mean_ci(values: pd.Series) -> tuple[float, float]:
    values = values.dropna().astype(float)
    mean = float(values.mean())
    ci = float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, ci


def build_figure(attribution_root: Path, paired_csv: Path, output: Path) -> None:
    metrics = attribution_metrics(attribution_root)
    representative = np.load(attribution_root / "cnmr" / "seed_41" / "hydrazone.npz")

    paired = pd.read_csv(paired_csv)
    paired = paired[paired["functional_group"].isin(MPS_GROUPS)].copy()
    per_group = (
        paired.groupby(["model", "functional_group"], as_index=False)["delta_f1"].mean()
    )

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.45, 1.0))
    left = grid[:, 0].subgridspec(3, 1, hspace=0.08)
    ax_input = fig.add_subplot(left[0])
    ax_mps = fig.add_subplot(left[1], sharex=ax_input)
    ax_xgb = fig.add_subplot(left[2], sharex=ax_input)

    x = np.linspace(0, 100, len(representative["input_mean"]))
    ax_input.plot(x, representative["input_mean"], color="#222222", linewidth=0.75)
    ax_input.set_ylabel("Mean raw\nintensity")
    ax_input.set_title(
        "A  Representative contrast: Hydrazone, 13C-NMR, Seed 41\n"
        "same MPS-true-positive / XGBoost-false-negative molecules (n=16)",
        loc="left",
    )

    mps = normalized_positive(representative["mps_mean"])
    xgb = normalized_positive(representative["xgb_shap_mean"])
    ax_mps.fill_between(x, mps, color="#377eb8", alpha=0.45)
    ax_mps.plot(x, mps, color="#1f5f99", linewidth=0.9)
    ax_mps.set_ylabel("MPS occlusion\nrelevance")
    ax_xgb.fill_between(x, xgb, color="#e66101", alpha=0.35)
    ax_xgb.plot(x, xgb, color="#c34f00", linewidth=0.75)
    ax_xgb.set_ylabel("XGBoost\nTreeSHAP")
    ax_xgb.set_xlabel("Normalized spectral position (%)")
    for axis in (ax_input, ax_mps, ax_xgb):
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    plt.setp(ax_input.get_xticklabels(), visible=False)
    plt.setp(ax_mps.get_xticklabels(), visible=False)

    ax_concentration = fig.add_subplot(grid[0, 1])
    measures = [
        ("Top 1% attribution mass", "mps_top1", "xgb_top1"),
        ("Effective support fraction", "mps_support", "xgb_support"),
    ]
    xpos = np.arange(len(measures))
    width = 0.34
    mps_means, mps_ci, xgb_means, xgb_ci = [], [], [], []
    for _, mps_key, xgb_key in measures:
        mean, ci = mean_ci(metrics[mps_key])
        mps_means.append(mean)
        mps_ci.append(ci)
        mean, ci = mean_ci(metrics[xgb_key])
        xgb_means.append(mean)
        xgb_ci.append(ci)
    ax_concentration.bar(
        xpos - width / 2,
        mps_means,
        width,
        yerr=mps_ci,
        capsize=4,
        label="MPS",
        color="#377eb8",
    )
    ax_concentration.bar(
        xpos + width / 2,
        xgb_means,
        width,
        yerr=xgb_ci,
        capsize=4,
        label="XGBoost",
        color="#e66101",
    )
    ax_concentration.set_xticks(xpos, [item[0].replace(" ", "\n") for item in measures])
    ax_concentration.set_ylim(0, 0.72)
    ax_concentration.set_ylabel("Fraction")
    ax_concentration.set_title(
        f"B  Attribution distribution for difficult MPS groups\n"
        f"{len(metrics)} group × modality × seed comparisons; mean ± 95% CI",
        loc="left",
    )
    ax_concentration.legend(frameon=False)
    ax_concentration.grid(axis="y", alpha=0.25)
    ax_concentration.spines[["top", "right"]].set_visible(False)

    ax_delta = fig.add_subplot(grid[1, 1])
    order = ["CNN", "XGBoost", "MPS", "TTN"]
    colors = ["#009E73", "#e66101", "#377eb8", "#E69F00"]
    for index, (model, color) in enumerate(zip(order, colors)):
        values = per_group.loc[per_group["model"] == model, "delta_f1"]
        mean, ci = mean_ci(values)
        ax_delta.bar(index, mean, color=color, width=0.68, yerr=ci, capsize=4)
        jitter = np.linspace(-0.18, 0.18, len(values))
        ax_delta.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=18,
            color="black",
            alpha=0.55,
            zorder=3,
        )
        ax_delta.text(index, mean + (0.018 if mean >= 0 else -0.028), f"{mean:+.3f}", ha="center")
    ax_delta.axhline(0, color="black", linewidth=0.9)
    ax_delta.set_xticks(range(len(order)), order)
    ax_delta.set_ylabel("Mean test ΔF1 (full preprocessing − raw)")
    ax_delta.set_title(
        "C  Effect of the complete preprocessing pipeline\n"
        "12 difficult groups; dots = group means over 5 spectra and Seeds 41–45",
        loc="left",
    )
    ax_delta.grid(axis="y", alpha=0.25)
    ax_delta.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Preliminary mechanistic evidence: distributed MPS relevance and preprocessing sensitivity",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.018,
        "Preliminary interpretation: MPS appears to use broader spectral evidence than XGBoost and loses performance after the full pipeline. "
        "This is consistent with information loss, but does not isolate Gaussian smoothing from resampling, FIR, sqrt, or SNV.",
        ha="center",
        fontsize=9,
        color="#8b1a1a",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    metrics.to_csv(output.with_name(output.stem + "_attribution_metrics.csv"), index=False)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attribution-root",
        type=Path,
        default=Path("tmp/raw_mps_xgb_attribution_partial"),
    )
    parser.add_argument(
        "--paired-csv",
        type=Path,
        default=Path(
            "outputs/functional_group_delta_heatmap_20261125/"
            "paired_per_class_f1_raw_preprocessed.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/pdf/preliminary_mps_smoothing_evidence.png"),
    )
    args = parser.parse_args()
    build_figure(args.attribution_root, args.paired_csv, args.output)


if __name__ == "__main__":
    main()
