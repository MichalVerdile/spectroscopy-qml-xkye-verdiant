#!/usr/bin/env python3
"""Measure one complete preprocessing pass without starting model training."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import socket
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--modality",
        choices=("cnmr", "hnmr", "ir", "msms_pos", "msms_neg"),
        required=True,
    )
    parser.add_argument("--input-dim", type=int, default=600)
    parser.add_argument("--preprocessing", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    loader_module = importlib.import_module(
        f"spectroscopy_qml.mps_classifier.{args.modality}.data_loader"
    )
    loader = loader_module.load_ir_data

    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    spectra, labels = loader(
        args.data_dir,
        target_length=args.input_dim,
        preprocessing=args.preprocessing,
        cache_dir=args.cache_dir,
        overwrite_cache=True,
    )
    elapsed_seconds = time.perf_counter() - start
    finished_at = datetime.now(timezone.utc)

    result = {
        "measurement": "raw_read_transform_cache_write_wall_time",
        "modality": args.modality,
        "input_dim": args.input_dim,
        "preprocessing": args.preprocessing,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_minutes": elapsed_seconds / 60.0,
        "samples": int(spectra.shape[0]),
        "spectrum_width": int(spectra.shape[1]),
        "labels": int(labels.shape[1]),
        "cache_bytes": directory_size(args.cache_dir),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
    }
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
