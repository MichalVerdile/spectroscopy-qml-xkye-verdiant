#!/usr/bin/env python3
"""Create slide-ready tables for the rarest functional groups."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
OUTPUT = ROOT / "outputs/rarest_functional_group_tables_20261209"

MODALITIES = ["cnmr", "hnmr", "ir", "msms_neg", "msms_pos"]
MODELS = ["CNN", "XGBoost", "MPS", "TTN"]
MODALITY_LABELS = {
    "cnmr": r"$^{13}$C-NMR",
    "hnmr": r"$^{1}$H-NMR",
    "ir": "IR",
    "msms_neg": "MS/MS(−)",
    "msms_pos": "MS/MS(+)",
}


def calculate(data: pd.DataFrame, n_rarest: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    support = data.groupby("functional_group")["support"].first().sort_values()
    selected = support.head(n_rarest).rename("support").reset_index()
    subset = data[data["functional_group"].isin(selected["functional_group"])].copy()

    seed_rows = []
    for (modality, model, seed), group in subset.groupby(["modality", "model", "seed"]):
        tp, fp, fn = group[["tp", "fp", "fn"]].sum()
        denominator = 2 * tp + fp + fn
        micro = 2 * tp / denominator if denominator else 0.0
        macro = group["f1"].mean()
        seed_rows.append((modality, model, seed, micro, macro))

    per_seed = pd.DataFrame(
        seed_rows, columns=["modality", "model", "seed", "micro_f1", "macro_f1"]
    )
    summary = (
        per_seed.groupby(["modality", "model"], sort=False)
        .agg(
            micro_mean=("micro_f1", "mean"),
            micro_sd=("micro_f1", "std"),
            macro_mean=("macro_f1", "mean"),
            macro_sd=("macro_f1", "std"),
        )
        .reset_index()
    )
    summary["modality"] = pd.Categorical(summary["modality"], MODALITIES, ordered=True)
    summary["model"] = pd.Categorical(summary["model"], MODELS, ordered=True)
    return summary.sort_values(["modality", "model"]), selected


def draw_table(summary: pd.DataFrame, n_rarest: int, output_path: Path) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=220, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.5,
        0.955,
        f"Results for the {n_rarest} Rarest Functional Groups",
        ha="center",
        va="top",
        fontsize=39,
        fontweight="normal",
        family="sans-serif",
    )

    left, right = 0.205, 0.795
    top, bottom = 0.855, 0.055
    header_h = 0.043
    data_top = top - header_h
    row_h = (data_top - bottom) / (len(MODALITIES) * len(MODELS))
    widths = [0.24, 0.19, 0.285, 0.285]
    xs = [left]
    for width in widths:
        xs.append(xs[-1] + (right - left) * width)

    line_color = "#222222"
    thin, thick = 0.75, 1.15

    # Outer frame and header.
    ax.add_patch(Rectangle((left, bottom), right - left, top - bottom, fill=False,
                           edgecolor=line_color, linewidth=thick))
    ax.plot([left, right], [data_top, data_top], color=line_color, linewidth=thick)
    for x in xs[1:-1]:
        ax.plot([x, x], [bottom, top], color=line_color, linewidth=thin)

    headers = ["Modality", "Model", "Micro-F1", "Macro-F1"]
    for i, header in enumerate(headers):
        ax.text((xs[i] + xs[i + 1]) / 2, top - header_h / 2, header,
                ha="center", va="center", fontsize=17, fontweight="bold", family="serif")

    lookup = summary.set_index(["modality", "model"])
    row_idx = 0
    for modality in MODALITIES:
        group_top = data_top - row_idx * row_h
        group_bottom = group_top - len(MODELS) * row_h
        ax.text((xs[0] + xs[1]) / 2, (group_top + group_bottom) / 2,
                MODALITY_LABELS[modality], ha="center", va="center",
                fontsize=16, family="serif")

        modality_rows = summary[summary["modality"] == modality]
        best_micro = modality_rows["micro_mean"].max()
        best_macro = modality_rows["macro_mean"].max()

        for model in MODELS:
            row = lookup.loc[(modality, model)]
            y = data_top - (row_idx + 0.5) * row_h
            ax.text(xs[1] + 0.03 * (right - left), y, model,
                    ha="left", va="center", fontsize=15.5, family="serif")

            micro_text = f"{row.micro_mean:.4f} ± {row.micro_sd:.4f}"
            macro_text = f"{row.macro_mean:.4f} ± {row.macro_sd:.4f}"
            ax.text((xs[2] + xs[3]) / 2, y, micro_text,
                    ha="center", va="center", fontsize=15.5, family="serif",
                    fontweight="bold" if abs(row.micro_mean - best_micro) < 1e-12 else "normal")
            ax.text((xs[3] + xs[4]) / 2, y, macro_text,
                    ha="center", va="center", fontsize=15.5, family="serif",
                    fontweight="bold" if abs(row.macro_mean - best_macro) < 1e-12 else "normal")
            row_idx += 1

        if modality != MODALITIES[-1]:
            ax.plot([left, right], [group_bottom, group_bottom], color=line_color, linewidth=thin)

    fig.savefig(output_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    for n_rarest in (5, 10):
        summary, selected = calculate(data, n_rarest)
        summary.to_csv(OUTPUT / f"results_{n_rarest}_rarest_functional_groups.csv", index=False)
        selected.to_csv(OUTPUT / f"selected_{n_rarest}_rarest_functional_groups.csv", index=False)
        draw_table(
            summary,
            n_rarest,
            OUTPUT / f"results_{n_rarest}_rarest_functional_groups.png",
        )


if __name__ == "__main__":
    main()
