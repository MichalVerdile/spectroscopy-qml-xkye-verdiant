#!/usr/bin/env python3
"""Back up the spectroscopy repositories to native macOS iCloud Drive.

Each independently extractable tar is transferred once, checked for iCloud
upload completion, then evicted locally. Run again to archive new/changed
files, including results from training jobs completed after the first backup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path


REPOSITORIES = (
    "spectroscopy-qml-xkye-verdiant",
    "spectroscopy-qml-ablation-further-study",
    "spectroscopy-qml-bestpp-p15",
    "spectroscopy-qml-raw-native-runner-01e270e",
    "spectroscopy-qml-paper-configuration-run",
)
ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"
DESTINATION = ICLOUD / "ZHAW-Cluster-Backup-2026-12" / "archives"
STATE = Path(__file__).resolve().parents[1] / "outputs/cluster_backup_state"
SSH = [
    "ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
    "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
    "-i", str(Path.home() / ".ssh/id_ed25519_zhaw"), "xkye@dallas.zhaw.ch",
]
BATCH_BYTES = 6 * 1024**3
FREE_RESERVE = 35 * 1024**3

WAIT_FOR_UPLOAD = r"""
import Foundation
var url = URL(fileURLWithPath: CommandLine.arguments[1])
var failures = 0
while true {
    do {
        url.removeAllCachedResourceValues()
        let values = try url.resourceValues(forKeys: [
            .isUbiquitousItemKey, .ubiquitousItemIsUploadedKey,
            .ubiquitousItemUploadingErrorKey, .ubiquitousItemDownloadingStatusKey
        ])
        if values.isUbiquitousItem == true && values.ubiquitousItemIsUploaded == true {
            if values.ubiquitousItemDownloadingStatus != .notDownloaded {
                try FileManager.default.evictUbiquitousItem(at: url)
            }
            print("Verified iCloud upload and requested local eviction")
            break
        }
        if let error = values.ubiquitousItemUploadingError { throw error }
        failures = 0
    } catch {
        failures += 1
        if failures == 1 || failures % 20 == 0 {
            print("Waiting after iCloud error: \(error.localizedDescription)")
        }
        if failures >= 120 {
            print("iCloud error persisted for 30 minutes")
            exit(1)
        }
    }
    Thread.sleep(forTimeInterval: 15)
}
"""


def inventory() -> list[dict]:
    command = (
        "cd && find " + " ".join(REPOSITORIES)
        + " -printf '%y\\0%s\\0%T@\\0%p\\0'"
    )
    payload = subprocess.check_output([*SSH, command])
    fields = payload.split(b"\0")
    if fields[-1] != b"" or (len(fields) - 1) % 4:
        raise RuntimeError("Incomplete cluster inventory")
    records = []
    for kind, size, mtime, path in zip(
        fields[0::4], fields[1::4], fields[2::4], fields[3::4]
    ):
        if kind not in (b"f", b"d", b"l"):
            raise RuntimeError(f"Unsupported item type: {kind!r}")
        records.append({
            "path": path.decode("utf-8"),
            "type": kind.decode("ascii"),
            "size": int(size),
            "mtime": mtime.decode("ascii"),
        })
    return records


def priority(record: dict) -> tuple[int, str]:
    path = record["path"]
    parts = Path(path).parts
    if len(parts) == 1 or parts[1] in {"src", "scripts", "cluster", "tests", "outputs"}:
        rank = 0
    elif path.endswith((".json", ".csv", ".xlsx", ".txt", ".npz", ".pdf")) and record["size"] < 20 * 1024**2:
        rank = 1
    elif "/benchmark/" in path or "/artifacts/" in path or "/logs/" in path:
        rank = 2
    elif "/data/raw/" in path or "/.git/" in path:
        rank = 3
    else:
        rank = 4
    return rank, path


def batches(records: list[dict]):
    batch, size, previous_rank = [], 0, None
    for record in sorted(records, key=priority):
        rank = priority(record)[0]
        cost = record["size"] + 2048 if record["type"] == "f" else 2048
        if batch and (size + cost > BATCH_BYTES or len(batch) >= 2000 or rank != previous_rank):
            yield batch, size
            batch, size = [], 0
        batch.append(record)
        size += cost
        previous_rank = rank
    if batch:
        yield batch, size


def uploaded(path: Path) -> None:
    subprocess.run(["swift", "-e", WAIT_FOR_UPLOAD, str(path)], check=True)


def finish_upload(pending_path: Path) -> None:
    serialized = pending_path.read_text(encoding="utf-8")
    metadata = json.loads(serialized)
    target = DESTINATION / metadata["archive"]
    manifest = target.with_suffix(".json")
    uploaded(target)
    if not manifest.exists():
        manifest.write_text(serialized, encoding="utf-8")
    uploaded(manifest)
    pending_path.rename(STATE / manifest.name)
    print(f"{target.stem}: complete", flush=True)


def archive(batch: list[dict], estimated_size: int, number: int, run_id: str) -> None:
    if shutil.disk_usage(DESTINATION).free < estimated_size + FREE_RESERVE:
        raise RuntimeError("Insufficient local staging space; previous uploads are retained")
    stem = f"{run_id}-{number:05d}"
    target = DESTINATION / f"{stem}.tar"
    manifest = DESTINATION / f"{stem}.json"
    if target.exists() or manifest.exists():
        raise RuntimeError(f"Archive name collision: {stem}")
    with tempfile.TemporaryDirectory(prefix="zhaw-backup-") as staging:
        temp = Path(staging) / target.name
        path_bytes = b"".join(item["path"].encode("utf-8") + b"\0" for item in batch)
        with temp.open("wb") as output:
            result = subprocess.run(
                [*SSH, "cd && tar --no-recursion -cf - --null -T -"],
                input=path_bytes, stdout=output, stderr=subprocess.PIPE,
            )
        if result.returncode:
            error = result.stderr.decode("utf-8", errors="replace")
            print(f"Archive failed, will be retried in a later pass: {error[:2000]}", flush=True)
            if result.returncode == 1 and "file changed as we read it" in error:
                return
            raise RuntimeError(f"Remote tar exited with {result.returncode}")
        with temp.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        size = temp.stat().st_size
        metadata = {
            "archive": target.name, "size": size, "sha256": digest, "items": batch,
        }
        serialized = json.dumps(metadata, indent=2) + "\n"
        pending_path = STATE / f"{stem}.pending"
        pending_path.write_text(serialized, encoding="utf-8")
        shutil.move(temp, target)
    print(f"{stem}: {len(batch)} items, {size / 1024**3:.2f} GiB; waiting for iCloud", flush=True)
    finish_upload(pending_path)


def main() -> None:
    if not ICLOUD.is_dir():
        raise RuntimeError("iCloud Drive is unavailable")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    for path in sorted(STATE.glob("*.pending")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if (DESTINATION / metadata["archive"]).exists():
            finish_upload(path)
        else:
            raise RuntimeError(f"Pending archive missing from iCloud Drive: {path}")
    existing = {}
    for path in sorted(STATE.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        existing.update((item["path"], item) for item in data["items"])
    pending = [item for item in inventory() if existing.get(item["path"]) != item]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    print(f"Pending: {len(pending)} items, {sum(x['size'] for x in pending if x['type'] == 'f') / 1024**3:.2f} GiB", flush=True)
    for number, (batch, size) in enumerate(batches(pending), 1):
        print(f"Preparing archive {number}: {len(batch)} items", flush=True)
        archive(batch, size, number, run_id)
    print("Backup pass finished. Re-run after the final training jobs complete.", flush=True)


def verify(*, sample: bool) -> None:
    """Check cloud confirmations and compare saved records with the live tree."""
    manifests = sorted(STATE.glob("*.json"))
    existing = {}
    cloud_files = []
    all_metadata = []
    for path in manifests:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        archive_path = DESTINATION / metadata["archive"]
        if archive_path.stat().st_size != metadata["size"]:
            raise RuntimeError(f"Incorrect archive size: {archive_path}")
        cloud_files.extend([archive_path, DESTINATION / path.name])
        all_metadata.append(metadata)
        existing.update((item["path"], item) for item in metadata["items"])
    if not all_metadata:
        raise RuntimeError("No completed archive manifests found")
    check_code = r"""
import Foundation
var failed = false
for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path)
    do {
        let values = try url.resourceValues(forKeys: [
            .isUbiquitousItemKey, .ubiquitousItemIsUploadedKey
        ])
        if values.isUbiquitousItem != true || values.ubiquitousItemIsUploaded != true {
            print("Unverified cloud file: \(path)")
            failed = true
        }
    } catch {
        print("Cannot inspect cloud file: \(path)")
        failed = true
    }
}
exit(failed ? 1 : 0)
"""
    subprocess.run(["swift", "-e", check_code, *map(str, cloud_files)], check=True)
    print(f"Verified iCloud status of {len(all_metadata)} archives and manifests.", flush=True)
    if sample:
        metadata = min(all_metadata, key=lambda item: item["size"])
        path = DESTINATION / metadata["archive"]
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != metadata["sha256"]:
            raise RuntimeError(f"Restored archive checksum mismatch: {path}")
        with tarfile.open(path) as archive_file:
            members = {item.name.rstrip("/"): item for item in archive_file}
            for record in metadata["items"]:
                member = members.get(record["path"].rstrip("/"))
                if member is None or (record["type"] == "f" and member.size != record["size"]):
                    raise RuntimeError(f"Archive member mismatch: {record['path']}")
        uploaded(path)
        print(f"Downloaded and validated sample archive: {path.name}", flush=True)
    current = inventory()
    missing = [item for item in current if existing.get(item["path"]) != item]
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "archives": len(all_metadata),
        "archive_bytes": sum(item["size"] for item in all_metadata),
        "current_items": len(current),
        "missing_or_changed": len(missing),
        "missing_bytes": sum(item["size"] for item in missing if item["type"] == "f"),
        "sample_restore_verified": sample,
    }
    print(json.dumps(report, indent=2), flush=True)
    if missing:
        raise SystemExit("Backup has pending or changed cluster items; run another pass.")
    if list(STATE.glob("*.pending")):
        raise SystemExit("Some archives have not yet completed cloud verification.")
    report_path = DESTINATION.parent / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    uploaded(report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--sample-restore", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(sample=args.sample_restore)
    else:
        main()
