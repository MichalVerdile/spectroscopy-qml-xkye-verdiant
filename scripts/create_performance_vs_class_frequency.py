#!/usr/bin/env python3
"""Create slide-ready class-frequency plots for rare functional groups."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
OUTPUT = ROOT / "outputs/rarest_functional_group_tables_20261209"


def build_data() -> pd.DataFrame:
    raw = pd.read_csv(INPUT)
    grouped = (
        raw.groupby(["functional_group", "model"], as_index=False)
        .agg(f1=("f1", "mean"), support=("support", "first"))
    )
    scores = grouped.pivot(index="functional_group", columns="model", values="f1")
    support = grouped.groupby("functional_group")["support"].first()
    result = pd.DataFrame(
        {
            "functional_group": scores.index,
            "support": support.reindex(scores.index).to_numpy(),
            "mps_f1": scores["MPS"].to_numpy(),
            "xgboost_f1": scores["XGBoost"].to_numpy(),
        }
    )
    result["delta_f1"] = result["mps_f1"] - result["xgboost_f1"]
    return result.sort_values("support").reset_index(drop=True)


def draw(data: pd.DataFrame, n_rarest: int, destination: Path) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=220, facecolor="white")
    fig.text(
        0.045,
        0.94,
        "Performance vs. Class Frequency",
        ha="left",
        va="top",
        fontsize=43,
        family="sans-serif",
    )
    ax = fig.add_axes([0.255, 0.17, 0.655, 0.61])

    rare = data.index < n_rarest
    next_support = data.loc[n_rarest, "support"]
    last_rare_support = data.loc[n_rarest - 1, "support"]
    boundary = np.sqrt(last_rare_support * next_support)

    ax.axvspan(1, boundary, color="#eaf6ee", alpha=0.9, zorder=0)
    ax.scatter(
        data.loc[~rare, "support"],
        data.loc[~rare, "delta_f1"],
        s=145,
        color="#75869f",
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    ax.scatter(
        data.loc[rare, "support"],
        data.loc[rare, "delta_f1"],
        s=145,
        color="#27ae60",
        edgecolor="white",
        linewidth=0.7,
        zorder=4,
    )

    log_support = np.log10(data["support"].to_numpy())
    slope, intercept = np.polyfit(log_support, data["delta_f1"].to_numpy(), 1)
    x_line = np.logspace(0, 5, 300)
    y_line = slope * np.log10(x_line) + intercept
    ax.plot(x_line, y_line, color="#e67e00", linewidth=3.2,
            linestyle=(0, (5, 3)), zorder=2)

    ax.axhline(0, color="#666666", linewidth=1.6, linestyle=(0, (4, 4)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(1, 100000)
    ax.set_ylim(-0.08, 0.16)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_xticklabels(["1", "10", "100", "1k", "10k", "100k"], fontsize=16)
    ax.set_yticks(np.arange(-0.08, 0.161, 0.04))
    ax.tick_params(axis="y", labelsize=16)
    ax.set_xlabel("Functional Group Support (log scale)", fontsize=20, labelpad=17)
    ax.set_ylabel(r"$\Delta$F1 Score", fontsize=20)
    ax.grid(axis="y", color="#c6c6c6", linewidth=1.0, alpha=0.65)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")

    rho = spearmanr(data["support"], data["delta_f1"]).statistic
    ax.text(0.02, 1.04, f"{n_rarest} rarest functional groups",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=19, color="#27ae60")
    ax.text(0.96, 1.04, rf"$\rho$ = {rho:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=19)

    fig.savefig(destination, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = build_data()
    data.to_csv(OUTPUT / "performance_vs_class_frequency_source.csv", index=False)
    for n_rarest in (5, 10, 15):
        draw(
            data,
            n_rarest,
            OUTPUT / f"performance_vs_class_frequency_{n_rarest}_rarest.png",
        )


if __name__ == "__main__":
    main()
