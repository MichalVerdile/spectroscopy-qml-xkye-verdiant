#!/usr/bin/env python3
"""Compare the hardest functional groups and their raw/preprocessed mean spectra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from rdkit import Chem, RDLogger

from spectroscopy_qml.benchmarking.preprocessing import (
    PreprocessingConfig,
    make_msms_spectrum,
    preprocess_spectra,
)

FUNCTIONAL_GROUP_SMARTS = {
    "Acid anhydride": "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "Acyl halide": "[CX3](=[OX1])[F,Cl,Br,I]",
    "Alcohol": "[#6][OX2H]",
    "Aldehyde": "[CX3H1](=O)[#6,H]",
    "Alkane": "[CX4;H3,H2]",
    "Alkene": "[CX3]=[CX3]",
    "Alkyne": "[CX2]#[CX2]",
    "Amide": "[NX3][CX3](=[OX1])[#6]",
    "Amine": "[NX3;H2,H1,H0;!$(NC=O)]",
    "Arene": "[cX3]1[cX3][cX3][cX3][cX3][cX3]1",
    "Azo compound": "[#6][NX2]=[NX2][#6]",
    "Carbamate": "[NX3][CX3](=[OX1])[OX2H0]",
    "Carboxylic acid": "[CX3](=O)[OX2H]",
    "Enamine": "[NX3][CX3]=[CX3]",
    "Enol": "[OX2H][#6X3]=[#6]",
    "Ester": "[#6][CX3](=O)[OX2H0][#6]",
    "Ether": "[OD2]([#6])[#6]",
    "Haloalkane": "[#6][F,Cl,Br,I]",
    "Hydrazine": "[NX3][NX3]",
    "Hydrazone": "[NX3][NX2]=[#6]",
    "Imide": "[CX3](=[OX1])[NX3][CX3](=[OX1])",
    "Imine": "[$([CX3]([#6])[#6]),$([CX3H][#6])]=[$([NX2][#6]),$([NX2H])]",
    "Isocyanate": "[NX2]=[C]=[O]",
    "Isothiocyanate": "[NX2]=[C]=[S]",
    "Ketone": "[#6][CX3](=O)[#6]",
    "Nitrile": "[NX1]#[CX2]",
    "Phenol": "[OX2H][cX3]:[c]",
    "Phosphine": "[PX3]",
    "Sulfide": "[#16X2H0]",
    "Sulfonamide": "[#16X4]([NX3])(=[OX1])(=[OX1])[#6]",
    "Sulfonate": "[#16X4](=[OX1])(=[OX1])([#6])[OX2H0]",
    "Sulfone": "[#16X4](=[OX1])(=[OX1])([#6])[#6]",
    "Sulfonic acid": "[#16X4](=[OX1])(=[OX1])([#6])[OX2H]",
    "Sulfoxide": "[#16X3]=[OX1]",
    "Thial": "[CX3H1](=S)[#6,H]",
    "Thioamide": "[NX3][CX3]=[SX1]",
    "Thiol": "[#16X2H]",
}
FUNCTIONAL_GROUPS = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in FUNCTIONAL_GROUP_SMARTS.items()
}
RDLogger.DisableLog("rdApp.*")


def get_functional_groups(smiles: str) -> list[int] | None:
    molecule = Chem.MolFromSmiles(str(smiles).strip().replace(" ", ""))
    if molecule is None:
        return None
    return [int(molecule.HasSubstructMatch(pattern)) for pattern in FUNCTIONAL_GROUPS.values()]


MODELS = ("CNN", "MPS", "TTN")
MODALITIES = {
    "cnmr": ("13C-NMR", "c_nmr_spectra", 10_000, "ppm", (-20.0, 230.0), True),
    "hnmr": ("1H-NMR", "h_nmr_spectra", 10_000, "ppm", (-2.0, 10.0), True),
    "ir": ("IR", "ir_spectra", 1_800, "cm$^{-1}$", (400.0, 4_000.0), False),
    "msms_neg": ("MS/MS(-)", "msms_negative_40ev", 10_000, "m/z", (0.0, 1_000.0), False),
    "msms_pos": ("MS/MS(+)", "msms_positive_40ev", 10_000, "m/z", (0.0, 1_000.0), False),
}
PREPROCESSING = PreprocessingConfig(
    resample="fir", smooth="gaussian:2", repr="sqrt", norm="snv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-summary", type=Path, required=True)
    parser.add_argument("--preprocessed-summary", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def weakness_label(value: float) -> str:
    if np.isclose(value, 0.0):
        return "Not detected (F1 = 0)"
    if value <= 0.10:
        return "Almost not detected (F1 <= 0.10)"
    if value <= 0.25:
        return "Very weak (F1 <= 0.25)"
    return "Bottom 10, but F1 > 0.25"


def build_tables(raw: pd.DataFrame, pre: pd.DataFrame, output_dir: Path):
    regimes = {"Raw": raw, "Preprocessed": pre}
    detail_rows = []
    model_rows = []
    global_scores = {}

    for regime, frame in regimes.items():
        frame = frame[frame["model"].isin(MODELS)].copy()
        for (modality, model), block in frame.groupby(["modality", "model"]):
            for rank, (_, row) in enumerate(block.nsmallest(10, "f1_mean").iterrows(), 1):
                detail_rows.append(
                    {
                        "regime": regime,
                        "modality": modality,
                        "model": model,
                        "rank": rank,
                        "functional_group": row.functional_group,
                        "f1_mean": row.f1_mean,
                        "f1_sd": row.f1_sd,
                        "support_mean": row.support_mean,
                        "interpretation": weakness_label(row.f1_mean),
                    }
                )

        model_agg = (
            frame.groupby(["model", "functional_group"], as_index=False)
            .agg(f1_mean=("f1_mean", "mean"), f1_sd_across_modalities=("f1_mean", "std"))
        )
        for model, block in model_agg.groupby("model"):
            for rank, (_, row) in enumerate(block.nsmallest(10, "f1_mean").iterrows(), 1):
                model_rows.append(
                    {
                        "regime": regime,
                        "model": model,
                        "rank": rank,
                        "functional_group": row.functional_group,
                        "mean_f1_across_modalities": row.f1_mean,
                        "sd_across_modalities": row.f1_sd_across_modalities,
                        "interpretation": weakness_label(row.f1_mean),
                    }
                )

        global_scores[regime] = (
            frame.groupby("functional_group")["f1_mean"].mean().sort_values()
        )

    detail = pd.DataFrame(detail_rows)
    by_model = pd.DataFrame(model_rows)
    comparison_rows = []
    for origin in ("Raw", "Preprocessed"):
        for rank, group in enumerate(global_scores[origin].head(10).index, 1):
            raw_value = float(global_scores["Raw"].loc[group])
            pre_value = float(global_scores["Preprocessed"].loc[group])
            comparison_rows.append(
                {
                    "selection": f"{origin} hardest 10",
                    "rank": rank,
                    "functional_group": group,
                    "raw_mean_f1": raw_value,
                    "preprocessed_mean_f1": pre_value,
                    "preprocessing_minus_raw": pre_value - raw_value,
                    "raw_interpretation": weakness_label(raw_value),
                    "preprocessed_interpretation": weakness_label(pre_value),
                }
            )
    comparison = pd.DataFrame(comparison_rows)
    detail.to_csv(output_dir / "bottom10_by_model_and_modality.csv", index=False)
    by_model.to_csv(output_dir / "bottom10_by_model.csv", index=False)
    comparison.to_csv(output_dir / "hardest10_raw_preprocessed_comparison.csv", index=False)
    return comparison, global_scores


def dense_rows(values: list, modality: str) -> list[np.ndarray]:
    if modality.startswith("msms"):
        return [make_msms_spectrum(value) for value in values]
    return [np.asarray(value, dtype=np.float32) for value in values]


def collect_mean_spectra(
    data_dir: Path, selected_groups: list[str], output_dir: Path
) -> dict:
    group_names = list(FUNCTIONAL_GROUPS)
    group_indices = np.array([group_names.index(group) for group in selected_groups])
    sums = {}
    counts = {}
    for modality, (_, _, raw_length, _, _, _) in MODALITIES.items():
        sums[(modality, "raw")] = np.zeros((len(selected_groups), raw_length), np.float64)
        sums[(modality, "preprocessed")] = np.zeros((len(selected_groups), 600), np.float64)
        counts[modality] = np.zeros(len(selected_groups), np.int64)

    parquet_files = sorted(data_dir.glob("*.parquet"))
    columns = ["smiles", *[details[1] for details in MODALITIES.values()]]
    for file_index, parquet_file in enumerate(parquet_files, 1):
        frame = pd.read_parquet(parquet_file, columns=columns)
        parsed = frame["smiles"].map(get_functional_groups)
        valid_labels = parsed.notna()
        if not valid_labels.any():
            continue
        labels_all = np.stack(parsed[valid_labels].to_numpy())[:, group_indices]
        frame = frame.loc[valid_labels].reset_index(drop=True)

        for modality, (_, column, raw_length, _, _, _) in MODALITIES.items():
            valid_spectra = frame[column].notna().to_numpy()
            selected = valid_spectra & labels_all.any(axis=1)
            if not selected.any():
                continue
            labels = labels_all[selected]
            rows = dense_rows(frame.loc[selected, column].tolist(), modality)
            raw = preprocess_spectra(rows, PreprocessingConfig(), raw_length)
            preprocessed = preprocess_spectra(rows, PREPROCESSING, 600)
            for group_index in range(len(selected_groups)):
                mask = labels[:, group_index].astype(bool)
                if mask.any():
                    sums[(modality, "raw")][group_index] += raw[mask].sum(axis=0)
                    sums[(modality, "preprocessed")][group_index] += preprocessed[mask].sum(axis=0)
                    counts[modality][group_index] += int(mask.sum())
        if file_index % 20 == 0 or file_index == len(parquet_files):
            print(f"Processed {file_index}/{len(parquet_files)} parquet files", flush=True)

    means = {}
    for modality in MODALITIES:
        for regime in ("raw", "preprocessed"):
            denominator = np.maximum(counts[modality], 1)[:, None]
            means[(modality, regime)] = sums[(modality, regime)] / denominator
    np.savez_compressed(
        output_dir / "mean_spectra_selected_hard_groups.npz",
        selected_groups=np.asarray(selected_groups),
        **{f"count_{key}": value for key, value in counts.items()},
        **{f"{modality}_{regime}": value for (modality, regime), value in means.items()},
    )
    return {"means": means, "counts": counts, "groups": selected_groups}


def spectral_axis(modality: str, length: int) -> tuple[np.ndarray, str, bool]:
    _, _, _, unit, limits, reverse = MODALITIES[modality]
    return np.linspace(limits[0], limits[1], length), unit, reverse


def plot_group_page(group: str, spectral: dict, group_index: int, title_prefix: str):
    fig, axes = plt.subplots(5, 2, figsize=(14, 17), constrained_layout=True)
    for row, (modality, details) in enumerate(MODALITIES.items()):
        label = details[0]
        count = int(spectral["counts"][modality][group_index])
        for column, regime in enumerate(("raw", "preprocessed")):
            values = spectral["means"][(modality, regime)][group_index]
            x, unit, reverse = spectral_axis(modality, len(values))
            axis = axes[row, column]
            axis.plot(x, values, color="#1F77B4" if regime == "raw" else "#D62728", lw=1.0)
            axis.set_title(f"{label} — {'Raw' if regime == 'raw' else 'Preprocessed (600 points)'}; n={count}")
            axis.set_xlabel(unit)
            axis.set_ylabel("Mean intensity")
            axis.grid(alpha=0.25, linewidth=0.5)
            if reverse:
                axis.invert_xaxis()
    fig.suptitle(
        f"{title_prefix}: {group}\nMean spectrum of all molecules containing this functional group",
        fontsize=16,
        fontweight="bold",
    )
    return fig


def write_spectral_sets(comparison: pd.DataFrame, spectral: dict, output_dir: Path) -> None:
    for selection, folder_name, pdf_name in (
        ("Raw hardest 10", "raw_hardest10", "raw_hardest10_spectra_raw_vs_preprocessed.pdf"),
        (
            "Preprocessed hardest 10",
            "preprocessed_hardest10",
            "preprocessed_hardest10_spectra_raw_vs_preprocessed.pdf",
        ),
    ):
        folder = output_dir / "spectra" / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        subset = comparison[comparison["selection"] == selection].sort_values("rank")
        with PdfPages(output_dir / pdf_name) as pdf:
            for row in subset.itertuples():
                index = spectral["groups"].index(row.functional_group)
                figure = plot_group_page(row.functional_group, spectral, index, selection)
                safe_name = row.functional_group.lower().replace(" ", "_").replace("/", "_")
                figure.savefig(folder / f"{row.rank:02d}_{safe_name}.png", dpi=180)
                pdf.savefig(figure)
                plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.raw_summary)
    preprocessed = pd.read_csv(args.preprocessed_summary)
    comparison, global_scores = build_tables(raw, preprocessed, args.output_dir)
    selected_groups = list(
        dict.fromkeys(
            list(global_scores["Raw"].head(10).index)
            + list(global_scores["Preprocessed"].head(10).index)
        )
    )
    (args.output_dir / "method.json").write_text(
        json.dumps(
            {
                "models": MODELS,
                "ranking": "Mean per-class test F1 across five modalities and Seeds 41-45",
                "preprocessing": PREPROCESSING.spec,
                "spectra": "Mean across every valid molecule containing the functional group",
                "selected_groups": selected_groups,
            },
            indent=2,
        )
        + "\n"
    )
    spectral = collect_mean_spectra(args.data_dir, selected_groups, args.output_dir)
    write_spectral_sets(comparison, spectral, args.output_dir)
    print(f"Wrote hardest-group comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
