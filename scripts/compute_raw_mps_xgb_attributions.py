#!/usr/bin/env python3
"""Compare raw MPS occlusion relevance with raw XGBoost TreeSHAP.

The two explanations are computed on the same positive test molecules.  For
groups listed as MPS strengths, the script preferentially selects molecules
that MPS classifies correctly and XGBoost misses; the inverse contrast is used
for XGBoost-listed groups.  This makes the resulting plots diagnostic of the
observed model-performance difference rather than generic feature-importance
plots.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import xgboost as xgb


MPS_GROUPS = [
    "Acid anhydride", "Acyl halide", "Azo compound", "Hydrazine", "Hydrazone",
    "Imine", "Isocyanate", "Isothiocyanate", "Phosphine", "Thial", "Thioamide", "Thiol",
]
XGB_GROUPS = [
    "Alkane", "Amide", "Amine", "Arene", "Carbamate", "Ester", "Ether",
    "Haloalkane", "Nitrile", "Sulfide", "Sulfonamide", "Sulfonate", "Sulfone", "Sulfoxide",
]
SELECTED_GROUPS = MPS_GROUPS + XGB_GROUPS

AXES = {
    "cnmr": (220.0, -20.0, "ppm"),
    "hnmr": (10.0, -2.0, "ppm"),
    "ir": (400.0, 4000.0, r"cm$^{-1}$"),
    "msms_neg": (0.0, 1000.0, "m/z"),
    "msms_pos": (0.0, 1000.0, "m/z"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=tuple(AXES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mps-checkpoint", type=Path, required=True)
    parser.add_argument("--xgb-booster-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=24)
    parser.add_argument("--windows", type=int, default=80)
    parser.add_argument("--window-overlap", type=float, default=0.5)
    parser.add_argument("--occlusion-window-batch", type=int, default=4)
    return parser.parse_args()


def model_kwargs(config) -> dict:
    fields = (
        "input_dim", "num_sites", "physical_dim", "bond_dim", "num_classes",
        "dropout_rate", "classifier_head", "num_sites_2", "physical_dim_2", "bond_dim_2",
    )
    return {name: getattr(config, name) for name in fields}


def load_mps_and_test(args: argparse.Namespace, device: torch.device):
    prefix = f"spectroscopy_qml.mps_classifier.{args.modality}"
    data_module = importlib.import_module(f"{prefix}.data_loader")
    model_module = importlib.import_module(f"{prefix}.model")
    config_module = importlib.import_module(f"{prefix}.config")
    checkpoint = torch.load(args.mps_checkpoint, map_location=device, weights_only=False)
    config = checkpoint.get("config", config_module.MODEL_CONFIG)
    model = model_module.MPSFunctionalGroupClassifier(**model_kwargs(config))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    loader = data_module.load_ir_data
    input_dim = int(getattr(config, "input_dim"))
    X, y = loader(
        args.data_dir,
        target_length=input_dim,
        max_files=None,
        apply_savgol=False,
        apply_snv=False,
        preprocessing=checkpoint.get("preprocessing", "none"),
    )
    fixed = checkpoint.get("fixed_split_indices")
    if fixed is None:
        raise RuntimeError("Checkpoint has no fixed_split_indices; exact test attribution is impossible")
    train_idx = np.asarray(fixed["train"], dtype=np.int64)
    test_idx = np.asarray(fixed["test"], dtype=np.int64)
    evaluator = importlib.import_module(f"{prefix}.evaluate")
    X = evaluator.apply_train_fitted_normalization(
        X, checkpoint.get("preprocessing", "none"), train_idx
    )
    thresholds = checkpoint.get("thresholds")
    if torch.is_tensor(thresholds):
        thresholds = thresholds.detach().cpu().numpy()
    if thresholds is None:
        thresholds = np.full(y.shape[1], 0.5, dtype=np.float32)
    return model, X[test_idx].astype(np.float32), y[test_idx].astype(np.int8), np.asarray(thresholds), list(data_module.FUNCTIONAL_GROUPS)


def mps_probabilities(model, X: np.ndarray, device: torch.device, label: int, batch_size: int = 256) -> np.ndarray:
    values = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            tensor = torch.from_numpy(X[start:start + batch_size]).to(device)
            values.append(torch.sigmoid(model(tensor)[:, label]).cpu().numpy())
    return np.concatenate(values)


def load_booster(path: Path) -> xgb.Booster:
    if not path.exists():
        raise FileNotFoundError(path)
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


def choose_samples(
    y: np.ndarray,
    mps_prob: np.ndarray,
    xgb_prob: np.ndarray,
    label: int,
    group: str,
    mps_threshold: float,
    max_samples: int,
) -> tuple[np.ndarray, str]:
    positive = np.flatnonzero(y[:, label] == 1)
    mps_correct = mps_prob > mps_threshold
    xgb_correct = xgb_prob > 0.5
    if group in MPS_GROUPS:
        contrast = positive[mps_correct[positive] & ~xgb_correct[positive]]
        reason = "MPS true positive / XGBoost false negative"
    else:
        contrast = positive[xgb_correct[positive] & ~mps_correct[positive]]
        reason = "XGBoost true positive / MPS false negative"
    if len(contrast) < min(6, max_samples):
        contrast = positive
        reason = "all positive test samples (contrast subset too small)"
    if len(contrast) > max_samples:
        # Evenly sample the deterministic test order; do not cherry-pick by confidence.
        contrast = contrast[np.linspace(0, len(contrast) - 1, max_samples).round().astype(int)]
    return contrast, reason


def occlusion_relevance(
    model,
    samples: np.ndarray,
    label: int,
    device: torch.device,
    windows: int,
    overlap: float,
    window_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    length = samples.shape[1]
    width = max(1, int(np.ceil(length / windows)))
    stride = max(1, int(round(width * (1.0 - overlap))))
    starts = list(range(0, length, stride))
    starts = [start for start in starts if start < length]
    base = mps_probabilities(model, samples, device, label, batch_size=256)
    total = np.zeros((len(samples), length), dtype=np.float32)
    counts = np.zeros(length, dtype=np.float32)
    for offset in range(0, len(starts), window_batch):
        current = starts[offset:offset + window_batch]
        blocked = np.repeat(samples[None, :, :], len(current), axis=0)
        for row, start in enumerate(current):
            blocked[row, :, start:min(length, start + width)] = 0.0
        flat = blocked.reshape(-1, length)
        altered = mps_probabilities(model, flat, device, label, batch_size=max(32, len(samples)))
        altered = altered.reshape(len(current), len(samples))
        for row, start in enumerate(current):
            stop = min(length, start + width)
            delta = base - altered[row]
            total[:, start:stop] += delta[:, None]
            counts[start:stop] += 1.0
    per_sample = total / np.maximum(counts, 1.0)[None, :]
    return per_sample.mean(axis=0), per_sample.std(axis=0, ddof=0)


def normalize_signed(values: np.ndarray) -> np.ndarray:
    scale = float(np.max(np.abs(values)))
    return values / scale if scale > 0 else values


def plot_group(
    output: Path,
    modality: str,
    seed: int,
    group: str,
    samples: np.ndarray,
    mps_mean: np.ndarray,
    mps_std: np.ndarray,
    shap_mean: np.ndarray,
    reason: str,
    mps_f1: float | None = None,
    xgb_f1: float | None = None,
) -> None:
    start, stop, unit = AXES[modality]
    axis = np.linspace(start, stop, samples.shape[1])
    spectrum = samples.mean(axis=0)
    spectrum = spectrum / max(float(np.max(np.abs(spectrum))), 1e-12)
    mps = normalize_signed(mps_mean)
    mps_uncertainty = mps_std / max(float(np.max(np.abs(mps_mean))), 1e-12)
    shap = normalize_signed(shap_mean)

    figure, axes = plt.subplots(3, 1, figsize=(12.5, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0, 1.0]})
    axes[0].plot(axis, spectrum, color="#222222", lw=0.9)
    axes[0].fill_between(axis, 0, spectrum, color="#BDBDBD", alpha=0.5)
    axes[0].set_ylabel("Mean input\n(scaled)")
    axes[0].set_title(f"{group} — {modality}, Seed {seed}\nSame raw test molecules for both explanations", fontweight="bold")

    axes[1].plot(axis, mps, color="#2166AC", lw=1.0)
    axes[1].fill_between(axis, mps - mps_uncertainty, mps + mps_uncertainty, color="#67A9CF", alpha=0.22)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].fill_between(axis, 0, mps, where=mps >= 0, color="#2166AC", alpha=0.35)
    axes[1].fill_between(axis, 0, mps, where=mps < 0, color="#B2182B", alpha=0.3)
    axes[1].set_ylabel("MPS occlusion\nrelevance")

    axes[2].plot(axis, shap, color="#D95F02", lw=1.0)
    axes[2].axhline(0, color="black", lw=0.5)
    axes[2].fill_between(axis, 0, shap, where=shap >= 0, color="#D95F02", alpha=0.38)
    axes[2].fill_between(axis, 0, shap, where=shap < 0, color="#7570B3", alpha=0.3)
    axes[2].set_ylabel("XGBoost mean\nTreeSHAP")
    axes[2].set_xlabel(unit)
    for item in axes:
        item.grid(alpha=0.18)
    if modality in {"cnmr", "hnmr"}:
        axes[2].invert_xaxis()
    score_text = "" if mps_f1 is None else f" | F1 MPS={mps_f1:.3f}, XGBoost={xgb_f1:.3f}"
    figure.text(0.5, 0.012, f"Selection: {reason}; n={len(samples)}{score_text}. Positive relevance supports the functional-group prediction.", ha="center", fontsize=8.5)
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, X_test, y_test, thresholds, labels = load_mps_and_test(args, device)
    rows = []
    for group in SELECTED_GROUPS:
        label = labels.index(group)
        booster_path = args.xgb_booster_dir / f"label_{label:02d}.ubj"
        if not booster_path.exists():
            print(f"Skipping {group}: missing {booster_path}", flush=True)
            continue
        booster = load_booster(booster_path)
        mps_prob = mps_probabilities(model, X_test, device, label)
        xgb_prob = booster.predict(xgb.DMatrix(X_test))
        chosen, reason = choose_samples(
            y_test, mps_prob, xgb_prob, label, group, float(thresholds[label]), args.max_samples
        )
        if len(chosen) == 0:
            print(f"Skipping {group}: no positive test samples", flush=True)
            continue
        samples = X_test[chosen]
        mps_mean, mps_std = occlusion_relevance(
            model, samples, label, device, args.windows, args.window_overlap, args.occlusion_window_batch
        )
        contributions = booster.predict(xgb.DMatrix(samples), pred_contribs=True)
        shap_mean = contributions[:, :-1].mean(axis=0).astype(np.float32)
        safe = group.lower().replace(" ", "_").replace("/", "_")
        np.savez_compressed(
            args.output_dir / f"{safe}.npz",
            input_mean=samples.mean(axis=0), mps_mean=mps_mean, mps_std=mps_std,
            xgb_shap_mean=shap_mean, selected_test_indices=chosen,
        )
        plot_group(
            args.output_dir / f"{safe}.png", args.modality, args.seed, group,
            samples, mps_mean, mps_std, shap_mean, reason,
        )
        rows.append({
            "modality": args.modality, "seed": args.seed, "functional_group": group,
            "label_index": label, "n_positive_test": int(y_test[:, label].sum()),
            "n_explained": len(chosen), "selection": reason,
            "mps_threshold": float(thresholds[label]), "booster": str(booster_path),
        })
        print(f"Completed {group}: n={len(chosen)}", flush=True)
    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["modality"])
        writer.writeheader(); writer.writerows(rows)
    (args.output_dir / "method.json").write_text(json.dumps({
        "mps": "sliding zero-baseline occlusion; probability drop",
        "xgboost": "native exact TreeSHAP via pred_contribs=True",
        "same_samples": True,
        "groups": SELECTED_GROUPS,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
