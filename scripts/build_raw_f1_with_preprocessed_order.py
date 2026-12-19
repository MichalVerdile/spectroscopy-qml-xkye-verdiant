#!/usr/bin/env python3
"""Plot raw per-class F1 using the exact functional-group order from preprocessing."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from plot_preprocessing_functional_group_analysis import (
    MODALITY_LABELS,
    MODELS,
    build_figure,
)


ROOT = Path(__file__).resolve().parents[1]
RAW_SUMMARY = ROOT / "outputs/raw_functional_group_error_analysis_20261122/per_class_summary_mean_sd.csv"
PRE_SUMMARY = ROOT / "outputs/preprocessed_functional_group_error_analysis_20261122/per_class_summary_mean_sd.csv"
OUTPUT = ROOT / "output/pdf"
IMAGE_DIR = OUTPUT / "raw_f1_preprocessed_order_images"
PDF_PATH = OUTPUT / "raw_functional_group_f1_preprocessed_order_all_spectra.pdf"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_SUMMARY)
    preprocessed = pd.read_csv(PRE_SUMMARY)

    with PdfPages(PDF_PATH) as pdf:
        for modality in MODALITY_LABELS:
            figure = build_figure(
                raw,
                modality,
                "Raw/native",
                "Ordered by the preprocessed mean F1 for direct comparison; native spectral resolution",
                MODELS,
                reference_summary=preprocessed,
            )
            figure.savefig(IMAGE_DIR / f"raw_f1_{modality}.png", dpi=300, bbox_inches="tight")
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)

    print(PDF_PATH)


if __name__ == "__main__":
    main()
