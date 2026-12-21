from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent / "manuscript" / "images" / "fig01_experimental_design.pdf"


def box(ax, xy, width, height, title, body, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.1, edgecolor=color, facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * 0.68, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=color)
    ax.text(x + width / 2, y + height * 0.34, body, ha="center", va="center",
            fontsize=8.2, color="#20252b", linespacing=1.25)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                linewidth=1.15, color="#53606d"))


fig, ax = plt.subplots(figsize=(12.5, 4.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

box(ax, (0.02, 0.34), 0.15, 0.32, "MSSD", "37 functional groups\n5 spectral modalities", "#1f4e79")
box(ax, (0.22, 0.57), 0.20, 0.28, "Raw/native", "10,000 points: NMR, MS/MS\n1,800 points: IR", "#a64b00")
box(ax, (0.22, 0.15), 0.20, 0.28, "Shared preprocessing", "FIR $\\rightarrow$ Gaussian ($\\sigma=2$)\n$\\rightarrow$ sqrt $\\rightarrow$ SNV\n$\\rightarrow$ 600 points", "#2f6b3b")
box(ax, (0.47, 0.34), 0.16, 0.32, "Controlled protocol", "Seeds 41--45\n80/10/10 stratified split\nthreshold = 0.5", "#6d4c7d")
box(ax, (0.68, 0.34), 0.13, 0.32, "Models", "CNN\nXGBoost\nMPS\nTTN", "#004f56")
box(ax, (0.85, 0.25), 0.13, 0.50, "Evaluation", "Micro-/Macro-F1\ntraining time\nlearning curves\nper-group F1", "#7a1f2b")

arrow(ax, (0.17, 0.50), (0.22, 0.71))
arrow(ax, (0.17, 0.50), (0.22, 0.29))
arrow(ax, (0.42, 0.71), (0.47, 0.53))
arrow(ax, (0.42, 0.29), (0.47, 0.47))
arrow(ax, (0.63, 0.50), (0.68, 0.50))
arrow(ax, (0.81, 0.50), (0.85, 0.50))

ax.text(0.5, 0.96, "Controlled comparison of representations and model families",
        ha="center", va="top", fontsize=13, fontweight="bold", color="#17212b")
ax.text(0.5, 0.035, "The identical molecule indices are reused across models and representation regimes.",
        ha="center", va="bottom", fontsize=8.5, color="#46515c")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
plt.close(fig)
