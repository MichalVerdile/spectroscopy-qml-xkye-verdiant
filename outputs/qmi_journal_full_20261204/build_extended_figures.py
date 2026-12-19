from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OUT = ROOT / "manuscript" / "images"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {"CNN": "#14966f", "XGBoost": "#e55300", "MPS": "#2474b5", "TTN": "#e9a000"}


def add_box(ax, x, y, w, h, title, body="", color="#24557a"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                       facecolor="white", edgecolor=color, linewidth=1.3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=color)
    if body:
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=8, color="#20262d", linespacing=1.2)


def add_arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13,
                                color="#53606d", linewidth=1.2))


def architecture_mps():
    fig, ax = plt.subplots(figsize=(12.5, 4.2))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    add_box(ax, .02, .35, .13, .30, "Spectrum", "raw/native or\n600-point input", "#1f4e79")
    add_box(ax, .20, .35, .15, .30, "Local feature map", "ordered spectral\nsegments", "#6d4c7d")
    add_box(ax, .40, .58, .17, .25, "Fine-scale branch", "more MPS sites\nlocal detail", "#2474b5")
    add_box(ax, .40, .17, .17, .25, "Coarse-scale branch", "fewer MPS sites\nbroad context", "#2474b5")
    add_box(ax, .62, .35, .16, .30, "Bidirectional MPS", "left$\\rightarrow$right and\nright$\\rightarrow$left\nstate aggregation", "#004f56")
    add_box(ax, .83, .35, .15, .30, "Readout", "concatenate + LayerNorm\n37 sigmoid logits", "#7a1f2b")
    add_arrow(ax, (.15, .50), (.20, .50)); add_arrow(ax, (.35, .50), (.40, .70)); add_arrow(ax, (.35, .50), (.40, .29))
    add_arrow(ax, (.57, .70), (.62, .55)); add_arrow(ax, (.57, .29), (.62, .45)); add_arrow(ax, (.78, .50), (.83, .50))
    ax.text(.5, .94, "Matrix product state classifier used in the benchmark", ha="center", va="top",
            fontsize=13, fontweight="bold")
    ax.text(.5, .04, "External preprocessing is varied experimentally; the ordered MPS contraction is unchanged.",
            ha="center", fontsize=8.5, color="#46515c")
    fig.savefig(OUT / "fig07_mps_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def architecture_ttn():
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    add_box(ax, .02, .35, .14, .30, "Spectrum", "raw/native or\n600-point input", "#1f4e79")
    add_box(ax, .20, .35, .17, .30, "Feature channels", "signal + first/second\nLorentz derivatives", "#6d4c7d")
    add_box(ax, .41, .35, .14, .30, "Overlapping leaves", "ordered segments\nL2-normalized states", "#2474b5")
    add_arrow(ax, (.16, .50), (.20, .50)); add_arrow(ax, (.37, .50), (.41, .50))
    leaf_x = np.linspace(.61, .78, 8)
    for x in leaf_x:
        ax.add_patch(Circle((x, .28), .018, color="#82b6d8", ec="#24557a"))
    levels = [(np.linspace(.62, .77, 4), .43), (np.linspace(.65, .74, 2), .59), (np.array([.695]), .74)]
    prev_x, prev_y = leaf_x, .28
    for xs, y in levels:
        for i, x in enumerate(xs):
            ax.plot([prev_x[2*i], x], [prev_y, y], color="#53606d", lw=1.1)
            ax.plot([prev_x[2*i+1], x], [prev_y, y], color="#53606d", lw=1.1)
            ax.add_patch(Circle((x, y), .020, color="#3f7fb0", ec="#24557a"))
        prev_x, prev_y = xs, y
    add_box(ax, .82, .35, .16, .30, "Readout", "root state + LayerNorm\n37 sigmoid logits", "#7a1f2b")
    add_arrow(ax, (.55, .50), (.59, .34)); add_arrow(ax, (.715, .74), (.82, .55))
    ax.text(.5, .96, "Tree tensor network classifier used in the benchmark", ha="center", va="top",
            fontsize=13, fontweight="bold")
    ax.text(.695, .15, "Pairwise hierarchical contractions", ha="center", fontsize=8.5, color="#46515c")
    fig.savefig(OUT / "fig08_ttn_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def load_summary(regime):
    folder = "preprocessed_functional_group_error_analysis_20261122" if regime == "Preprocessed" else "raw_functional_group_error_analysis_20261122"
    return pd.read_csv(REPO / "outputs" / folder / "per_class_summary_mean_sd.csv")


def top10_cnmr():
    raw = load_summary("Raw")
    pre = load_summary("Preprocessed")
    support = (raw[raw.modality.eq("cnmr")].groupby("functional_group").support_mean.mean().sort_values(ascending=False))
    groups = support.head(10).index.tolist()[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True, sharex=True)
    for ax, df, title in zip(axes, [raw, pre], ["Raw/native", "Shared preprocessing"]):
        d = df[df.modality.eq("cnmr")]
        y = np.arange(len(groups)); width = .19
        for i, model in enumerate(["CNN", "XGBoost", "MPS", "TTN"]):
            s = d[d.model.eq(model)].set_index("functional_group").reindex(groups)
            ax.barh(y + (i-1.5)*width, s.f1_mean, height=width, xerr=s.f1_sd,
                    color=COLORS[model], label=model, alpha=.92, capsize=1.5)
        ax.set_title(title, fontweight="bold"); ax.set_xlim(0, 1.03); ax.grid(axis="x", alpha=.22)
        ax.set_xlabel("Test F1 (mean $\\pm$ SD across Seeds 41--45)")
    axes[0].set_yticks(np.arange(len(groups)), groups)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(.5, .935),
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(
        "$^{13}$C-NMR: 10 most frequent functional groups",
        y=.975,
        fontsize=17,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, .03, 1, .855))
    fig.savefig(OUT / "fig09_cnmr_top10_functional_groups.pdf", bbox_inches="tight")
    plt.close(fig)


def ir_error_profiles():
    raw = load_summary("Raw")
    pre = load_summary("Preprocessed")
    groups = sorted(raw.functional_group.unique())
    models = ["CNN", "XGBoost", "MPS", "TTN"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 14), sharex=True, sharey=True)
    for row, (regime, df) in enumerate([("Raw/native", raw), ("Shared preprocessing", pre)]):
        d = df[df.modality.eq("ir")]
        for col, (metric, label) in enumerate([("precision_mean", "False-discovery rate (1 - precision)"),
                                               ("recall_mean", "Missed-positive rate (1 - recall)")]):
            mat = np.column_stack([
                1 - d[d.model.eq(m)].set_index("functional_group").reindex(groups)[metric].to_numpy()
                for m in models
            ])
            im = axes[row, col].imshow(mat, aspect="auto", vmin=0, vmax=1, cmap="magma_r")
            axes[row, col].set_title(f"{regime}: {label}", fontsize=10, fontweight="bold")
            axes[row, col].set_xticks(range(4), models, rotation=20)
    for ax in axes[:, 0]: ax.set_yticks(range(len(groups)), groups, fontsize=7)
    fig.suptitle("IR per-functional-group error profiles (test set, Seeds 41--45)", y=.995, fontweight="bold")
    fig.subplots_adjust(left=.18, right=.88, top=.96, bottom=.05, wspace=.12, hspace=.12)
    colorbar_axis = fig.add_axes([.91, .35, .014, .30])
    fig.colorbar(im, cax=colorbar_axis, label="Error rate")
    fig.savefig(OUT / "fig10_ir_error_profiles_raw_preprocessed.pdf", bbox_inches="tight")
    plt.close(fig)


architecture_mps()
architecture_ttn()
top10_cnmr()
ir_error_profiles()
