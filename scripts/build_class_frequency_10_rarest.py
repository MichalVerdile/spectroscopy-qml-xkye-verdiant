from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_metrics_all_seeds.csv"
OUTPUT_DIR = ROOT / "outputs/class_frequency_10_rarest_20261211"


def main() -> None:
    data = pd.read_csv(SOURCE)

    per_model = (
        data.groupby(["functional_group", "modality", "model"], as_index=False)["f1"]
        .mean()
        .pivot(index=["functional_group", "modality"], columns="model", values="f1")
        .reset_index()
    )
    per_model["difference"] = (
        per_model[["MPS", "TTN"]].max(axis=1)
        - per_model[["CNN", "XGBoost"]].max(axis=1)
    )
    class_difference = per_model.groupby("functional_group")["difference"].mean()

    support = (
        data[data["model"] == "CNN"]
        .groupby("functional_group")["support"]
        .mean()
    )
    frame = pd.concat([support.rename("support"), class_difference], axis=1).dropna()
    frame = frame.sort_values("support")
    frame["rare"] = False
    frame.loc[frame.index[:10], "rare"] = True

    rho = stats.spearmanr(frame["support"], frame["difference"]).statistic
    pearson = stats.pearsonr(np.log10(frame["support"]), frame["difference"]).statistic
    slope, intercept = np.polyfit(np.log10(frame["support"]), frame["difference"] * 100, 1)
    trend_x = np.logspace(np.log10(frame["support"].min()), np.log10(frame["support"].max()), 300)
    trend_y = intercept + slope * np.log10(trend_x)

    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    rare = frame[frame["rare"]]
    other = frame[~frame["rare"]]
    ax.scatter(rare["support"], rare["difference"] * 100, s=55, label="10 least frequent groups")
    ax.scatter(other["support"], other["difference"] * 100, s=55, marker="s", label="Remaining 27 groups")
    ax.plot(trend_x, trend_y, linestyle="--", linewidth=1.8, label="Least-squares trend")
    ax.axhline(0, color="0.45", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Positive test-set support (log scale)")
    ax.set_ylabel("Best-of-family F1 difference (percentage points)")
    ax.text(
        0.02,
        0.97,
        f"Spearman ρ = {rho:.3f}\nPearson r = {pearson:.3f}",
        transform=ax.transAxes,
        va="top",
    )
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / "fig11_class_frequency.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "fig11_class_frequency.pdf", bbox_inches="tight")
    frame.reset_index().to_csv(OUTPUT_DIR / "fig11_class_frequency_10_rarest_source.csv", index=False)


if __name__ == "__main__":
    main()
