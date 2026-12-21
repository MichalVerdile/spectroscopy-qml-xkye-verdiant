#!/usr/bin/env python3
"""Figures that directly answer the supervisor's functional-group questions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "supervisor_error_analysis_20261126"
RAW_CLASS = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
PRE_CLASS = ROOT / "outputs/preprocessed_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
RAW_RUN = ROOT / "outputs/raw_xgboost_values_20261125/raw_native_seed41_45_average_results_with_phase_times.xlsx"
PRE_RUN = ROOT / "outputs/timing_phase_average_20261118/preprocessed_seed41_45_average_results_with_phase_times.xlsx"

MODELS = ["CNN", "XGBoost", "MPS", "TTN"]
MODEL_COLORS = {
    "CNN": "#009E73",
    "XGBoost": "#D55E00",
    "MPS": "#0072B2",
    "TTN": "#E69F00",
}
TIE_COLOR = "#777777"
REGIME_COLORS = {"Raw": "#4C78A8", "Preprocessed": "#E45756"}


def seed_sheet(path: Path) -> pd.DataFrame:
    sheet = load_workbook(path, data_only=True)["Seed data"]
    rows = list(sheet.values)
    return pd.DataFrame(rows[1:], columns=rows[0])


def save_both(figure: plt.Figure, stem: str) -> None:
    figure.savefig(OUT / f"{stem}.png", dpi=260, bbox_inches="tight")
    figure.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_overall_performance() -> pd.DataFrame:
    frames = []
    for regime, path in (("Raw", RAW_RUN), ("Preprocessed", PRE_RUN)):
        data = seed_sheet(path)
        per_seed = (
            data.groupby(["Model", "Seed"])[["Micro-F1", "Macro-F1"]]
            .mean()
            .reset_index()
        )
        per_seed["Regime"] = regime
        frames.append(per_seed)
    seed_values = pd.concat(frames, ignore_index=True)
    summary = (
        seed_values.groupby(["Regime", "Model"])[["Micro-F1", "Macro-F1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["regime", "model", "micro_mean", "micro_sd", "macro_mean", "macro_sd"]
    summary.to_csv(OUT / "overall_micro_macro_summary.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    x = np.arange(len(MODELS))
    width = 0.36
    for axis, metric, title in zip(
        axes,
        ("Micro-F1", "Macro-F1"),
        ("Overall Micro-F1", "Overall Macro-F1"),
    ):
        for offset, regime in ((-width / 2, "Raw"), (width / 2, "Preprocessed")):
            block = summary[summary.regime == regime].set_index("model").reindex(MODELS)
            mean_column = "micro_mean" if metric == "Micro-F1" else "macro_mean"
            sd_column = "micro_sd" if metric == "Micro-F1" else "macro_sd"
            bars = axis.bar(
                x + offset,
                block[mean_column],
                width,
                yerr=block[sd_column],
                capsize=3,
                color=REGIME_COLORS[regime],
                label=regime,
            )
            axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.set_xticks(x, MODELS)
        axis.set_ylim(0, 0.92 if metric == "Micro-F1" else 0.58)
        axis.set_ylabel("F1 score")
        axis.set_title(title, fontweight="bold", y=1.15)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.11),
            ncol=2,
            fontsize=10,
            handlelength=1.8,
            columnspacing=1.5,
        )
    figure.suptitle(
        "General model performance: mean ± SD across Seeds 41–45\n"
        "Each seed is first averaged over all five spectra",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    figure.subplots_adjust(left=0.075, right=0.98, bottom=0.13, top=0.70, wspace=0.25)
    save_both(figure, "01_overall_model_performance")
    return summary


def aggregated_group_scores(data: pd.DataFrame) -> pd.DataFrame:
    return data.groupby(["functional_group", "model"])["f1"].mean().unstack().reindex(columns=MODELS)


def plot_group_winners(raw: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    raw_scores = aggregated_group_scores(raw)
    pre_scores = aggregated_group_scores(pre)
    groups = sorted(raw_scores.index)
    rows = []
    winner_codes = np.zeros((len(groups), 2), dtype=int)
    labels: list[list[str]] = []
    for row_index, group in enumerate(groups):
        row_labels = []
        for column_index, (regime, scores) in enumerate((("Raw", raw_scores), ("Preprocessed", pre_scores))):
            values = scores.loc[group]
            score = float(values.max())
            tied = values.index[np.isclose(values.to_numpy(), score, atol=1e-12)].tolist()
            winner = str(tied[0]) if len(tied) == 1 else "Tie"
            second = float(values.nlargest(2).iloc[1])
            winner_codes[row_index, column_index] = MODELS.index(winner) if winner != "Tie" else len(MODELS)
            row_labels.append(f"{winner}\nF1={score:.3f}")
            rows.append(
                {
                    "functional_group": group,
                    "regime": regime,
                    "winner": winner,
                    "winner_f1": score,
                    "margin_to_second": score - second,
                }
            )
        labels.append(row_labels)
    winners = pd.DataFrame(rows)
    winners.to_csv(OUT / "best_model_per_functional_group.csv", index=False)

    cmap = ListedColormap([MODEL_COLORS[model] for model in MODELS] + [TIE_COLOR])
    figure, axis = plt.subplots(figsize=(8.2, 14.5), constrained_layout=True)
    axis.imshow(winner_codes, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(MODELS) + 0.5)
    axis.set_xticks([0, 1], ["Raw input", "Full preprocessing"])
    axis.set_yticks(range(len(groups)), groups, fontsize=8.5)
    axis.set_title(
        "Best model for each functional group\n"
        "Mean test F1 across five spectra and Seeds 41–45",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    for row_index in range(len(groups)):
        for column_index in range(2):
            axis.text(
                column_index,
                row_index,
                labels[row_index][column_index],
                ha="center",
                va="center",
                color="white" if winner_codes[row_index, column_index] != 3 else "black",
                fontsize=7.2,
                fontweight="bold",
            )
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, color=MODEL_COLORS[m], label=m) for m in MODELS]
    handles.append(plt.Line2D([0], [0], marker="s", linestyle="", markersize=10, color=TIE_COLOR, label="Tie"))
    axis.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.055), frameon=False)
    axis.set_xlabel("Input regime", fontweight="bold")
    axis.set_ylabel("Functional group", fontweight="bold")
    save_both(figure, "02_best_model_by_functional_group")
    return winners


def plot_hypothesis_evidence(raw: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    keys = ["modality", "model", "seed", "functional_group"]
    paired = raw[keys + ["f1", "support"]].merge(
        pre[keys + ["f1"]], on=keys, suffixes=("_raw", "_pre"), validate="one_to_one"
    )
    paired["delta_f1"] = paired["f1_pre"] - paired["f1_raw"]
    paired.to_csv(OUT / "paired_f1_deltas.csv", index=False)
    model_delta = paired.groupby("model")["delta_f1"].mean().reindex(MODELS)
    modality_delta = paired.groupby("modality")["delta_f1"].mean().sort_values()
    group_delta = (
        paired.groupby("functional_group")
        .agg(delta_f1=("delta_f1", "mean"), support=("support", "mean"))
        .sort_values("delta_f1")
        .head(10)
    )
    group_delta.to_csv(OUT / "top10_deteriorated_groups_with_support.csv")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.8), constrained_layout=True)
    colors = ["#D55E00" if value < 0 else "#0072B2" for value in model_delta]
    bars = axes[0].barh(model_delta.index, model_delta.values, color=colors)
    axes[0].bar_label(bars, fmt="%+.3f", padding=3, fontsize=9)
    axes[0].axvline(0, color="#333333", linewidth=0.8)
    axes[0].set_xlim(-0.13, 0.16)
    axes[0].set_title("A. Mean ΔF1 by model", fontweight="bold")
    axes[0].set_xlabel("ΔF1 = preprocessed − raw")

    modality_names = {
        "cnmr": "13C-NMR",
        "hnmr": "1H-NMR",
        "ir": "IR",
        "msms_neg": "MS/MS(−)",
        "msms_pos": "MS/MS(+)",
    }
    colors = ["#D55E00" if value < 0 else "#0072B2" for value in modality_delta]
    bars = axes[1].barh([modality_names[x] for x in modality_delta.index], modality_delta.values, color=colors)
    axes[1].bar_label(bars, fmt="%+.3f", padding=3, fontsize=9)
    axes[1].axvline(0, color="#333333", linewidth=0.8)
    axes[1].set_xlim(-0.13, 0.07)
    axes[1].set_title("B. Mean ΔF1 by spectrum", fontweight="bold")
    axes[1].set_xlabel("ΔF1 = preprocessed − raw")

    sulfur = {"Sulfonamide", "Sulfide", "Sulfone", "Sulfoxide", "Sulfonate", "Thioamide"}
    colors = ["#CC79A7" if group in sulfur else "#777777" for group in group_delta.index]
    bars = axes[2].barh(group_delta.index[::-1], group_delta.delta_f1.values[::-1], color=colors[::-1])
    axes[2].bar_label(bars, fmt="%+.3f", padding=3, fontsize=8)
    axes[2].axvline(0, color="#333333", linewidth=0.8)
    axes[2].set_xlim(-0.15, 0.01)
    axes[2].set_title("C. Ten largest group decreases", fontweight="bold")
    axes[2].set_xlabel("Mean ΔF1")
    axes[2].text(
        0.98,
        0.02,
        "Purple = sulfur-containing group",
        transform=axes[2].transAxes,
        ha="right",
        fontsize=8,
    )
    figure.suptitle(
        "Evidence relevant to the information-loss hypothesis",
        fontsize=15,
        fontweight="bold",
    )
    save_both(figure, "03_preprocessing_information_loss_evidence")
    return group_delta


def plot_modality_winner_counts(raw: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime, frame in (("Raw", raw), ("Preprocessed", pre)):
        means = frame.groupby(["modality", "functional_group", "model"])["f1"].mean().reset_index()
        means["winner"] = means.groupby(["modality", "functional_group"])["f1"].transform("max").eq(means["f1"])
        winners = means[means.winner].copy()
        # Exact ties are retained; they are rare and scientifically preferable to arbitrary tie-breaking.
        count = winners.groupby(["modality", "model"]).size().rename("groups_won").reset_index()
        count["regime"] = regime
        rows.append(count)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT / "functional_group_wins_by_modality.csv", index=False)

    modalities = ["cnmr", "hnmr", "ir", "msms_neg", "msms_pos"]
    names = ["13C-NMR", "1H-NMR", "IR", "MS/MS(−)", "MS/MS(+)"]
    figure, axes = plt.subplots(2, 1, figsize=(11.5, 8.2), sharex=True, constrained_layout=True)
    for axis, regime in zip(axes, ("Raw", "Preprocessed")):
        block = result[result.regime == regime].pivot(index="modality", columns="model", values="groups_won").fillna(0)
        block = block.reindex(index=modalities, columns=MODELS, fill_value=0)
        left = np.zeros(len(modalities))
        for model in MODELS:
            values = block[model].to_numpy()
            axis.barh(names, values, left=left, color=MODEL_COLORS[model], label=model)
            for row, (start, value) in enumerate(zip(left, values)):
                if value >= 3:
                    axis.text(start + value / 2, row, f"{int(value)}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            left += values
        axis.set_title(regime, fontweight="bold")
        axis.set_ylabel("Spectrum")
        axis.grid(axis="x", alpha=0.2)
    axes[0].legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    axes[-1].set_xlabel("Number of functional groups for which the model has the highest F1")
    axes[-1].text(
        1.0,
        -0.2,
        "Exact ties are counted for every tied model; totals can therefore exceed 37.",
        transform=axes[-1].transAxes,
        ha="right",
        fontsize=8,
    )
    figure.suptitle("Best algorithm depends strongly on the spectrum", fontsize=15, fontweight="bold")
    save_both(figure, "04_functional_group_wins_by_spectrum")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_CLASS)
    pre = pd.read_csv(PRE_CLASS)
    plot_overall_performance()
    plot_group_winners(raw, pre)
    plot_hypothesis_evidence(raw, pre)
    plot_modality_winner_counts(raw, pre)
    print(f"Wrote supervisor figures to {OUT}")


if __name__ == "__main__":
    main()
