#!/usr/bin/env python3
"""Aggregate matched spectral-shift evaluations over Seeds 41--45."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


MODELS = ("raw_cnn", "raw_d8", "raw_d12", "preprocessed_cnn")
LABELS = {"raw_cnn": "Raw CNN", "raw_d8": "Raw D8", "raw_d12": "Raw D12", "preprocessed_cnn": "Preprocessed CNN"}
MODALITIES = {"cnmr": r"$^{13}$C-NMR", "hnmr": r"$^1$H-NMR"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    directory = parser.parse_args().result_dir
    records = []
    for modality in MODALITIES:
        for model in MODELS:
            for seed in range(41, 46):
                path = directory / f"{modality}_{model}_seed_{seed}.json"
                item = json.loads(path.read_text())
                if len(item["shifts"]) != 9:
                    raise ValueError(f"Incomplete experiment: {path}")
                for shift in item["shifts"]:
                    records.append({"modality": modality, "architecture": model, "seed": seed,
                                    "input_width": item["input_width"],
                                    **{key: val for key, val in shift.items() if key != "per_class_f1"}})
    frame = pd.DataFrame(records)
    frame.to_csv(directory / "spectral_shift_results_all_seeds.csv", index=False)
    metrics = ["micro_f1", "macro_f1", "delta_micro_f1", "delta_macro_f1", "prediction_agreement_with_unshifted"]
    signed = frame.groupby(["modality", "architecture", "reference_shift_600"])[metrics].agg(["mean", "std"])
    signed.columns = [f"{name}_{stat}" for name, stat in signed.columns]
    signed.reset_index().to_csv(directory / "spectral_shift_signed_summary.csv", index=False)
    frame["absolute_reference_shift"] = frame["reference_shift_600"].abs()
    paired = frame.groupby(["modality", "architecture", "seed", "absolute_reference_shift"])[metrics].mean().reset_index()
    summary = paired.groupby(["modality", "architecture", "absolute_reference_shift"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(directory / "spectral_shift_direction_averaged_summary.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for row, modality in enumerate(MODALITIES):
        for col, metric in enumerate(("delta_micro_f1", "delta_macro_f1")):
            ax = axes[row, col]
            for name in MODELS:
                group = summary[(summary.modality == modality) & (summary.architecture == name)]
                x = 100 * group.absolute_reference_shift / 599
                mean = 100 * group[f"{metric}_mean"]
                sd = 100 * group[f"{metric}_std"]
                ax.errorbar(x, mean, yerr=sd, marker="o", capsize=3, label=LABELS[name])
            ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
            ax.set_title(f"{MODALITIES[modality]} — {'Micro-F1' if col == 0 else 'Macro-F1'}")
            ax.set_ylabel("Change from unshifted F1 (pp)")
            ax.grid(alpha=0.2)
            if row == 1:
                ax.set_xlabel("Absolute spectral shift (% of axis)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"spectral_shift_robustness.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Summarized {len(frame)} evaluations in {directory}")


if __name__ == "__main__":
    main()
