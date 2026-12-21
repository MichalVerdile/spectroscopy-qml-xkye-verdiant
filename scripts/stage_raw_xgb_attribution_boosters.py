#!/usr/bin/env python3
"""Materialize only the XGBoost label boosters needed for attribution jobs."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


COMMIT = "a595ef08a4e98f29c3bd0165b6ffcfd0cff87d8f"
LABELS = (0, 1, 10, 18, 19, 21, 22, 23, 27, 34, 35, 36, 4, 7, 8, 9, 11, 15, 16, 17, 25, 28, 29, 30, 31, 33)
TREE_ROOT = "results/xgboost_raw_native_2026-11-20"


def run(*args: str, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(args, input=input_bytes, check=True, stdout=subprocess.PIPE).stdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    output = args.output.resolve()
    tree = run("git", "-C", str(repo), "ls-tree", "-r", "--name-only", COMMIT, TREE_ROOT).decode()
    model_paths = sorted(path for path in tree.splitlines() if path.endswith("_xgboost_model.pickle"))
    if len(model_paths) != 25:
        raise RuntimeError(f"Expected 25 final XGBoost models, found {len(model_paths)}")

    manifest = []
    for model_path in model_paths:
        match = re.search(r"/([^/]+)/seed_(\d+)/attempts/", model_path)
        if not match:
            raise RuntimeError(f"Cannot parse modality/seed from {model_path}")
        modality, seed = match.group(1), int(match.group(2))
        attempt_root = model_path.split("/artifacts/", 1)[0]
        target_dir = output / modality / f"seed_{seed}"
        target_dir.mkdir(parents=True, exist_ok=True)
        for label in LABELS:
            source = f"{attempt_root}/label_models/label_{label:02d}.ubj"
            target = target_dir / f"label_{label:02d}.ubj"
            if target.exists() and target.stat().st_size > 256:
                prefix = target.read_bytes()[:32]
                if not prefix.startswith(b"version https://git-lfs"):
                    continue
            pointer = run("git", "-C", str(repo), "show", f"{COMMIT}:{source}")
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(run("git", "-C", str(repo), "lfs", "smudge", input_bytes=pointer))
            temporary.replace(target)
            print(f"staged {modality} seed {seed} label {label:02d}: {target.stat().st_size / 1e6:.1f} MB", flush=True)
        manifest.append({"modality": modality, "seed": seed, "attempt_root": attempt_root})

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = list(output.glob("*/seed_*/label_*.ubj"))
    total = sum(path.stat().st_size for path in files)
    print(f"complete: {len(files)} boosters, {total / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
