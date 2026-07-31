"""Atomic reference-only best-checkpoint promotion."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path


LABELS = ("best_energy", "best_psnr", "best_ssim", "best_lpips", "best_asset_valid", "best_apex", "latest")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _finite_metrics(record: dict) -> bool:
    required = ("validation_energy", "psnr", "ssim", "lpips", "geometric_residual")
    return all(math.isfinite(float(record[name])) for name in required)


def apex_key(record: dict) -> tuple:
    return (
        not bool(record["finite_tensors"]),
        not bool(record["complete_coverage"]),
        not bool(record["asset_valid"]),
        float(record["validation_energy"]),
        float(record["lpips"]),
        -float(record["psnr"]),
        -float(record["ssim"]),
        float(record["geometric_residual"]),
        int(record["global_step"]),
    )


class PromotionManager:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict] = {}
        for label in LABELS:
            path = self.root / f"{label}.json"
            if path.is_file():
                self.records[label] = json.loads(path.read_text(encoding="utf-8"))

    def _better(self, label: str, candidate: dict, current: dict | None) -> bool:
        if current is None:
            return True
        if label == "latest":
            return int(candidate["global_step"]) > int(current["global_step"])
        if label == "best_energy":
            return float(candidate["validation_energy"]) < float(current["validation_energy"])
        if label == "best_psnr":
            return float(candidate["psnr"]) > float(current["psnr"])
        if label == "best_ssim":
            return float(candidate["ssim"]) > float(current["ssim"])
        if label == "best_lpips":
            return float(candidate["lpips"]) < float(current["lpips"])
        if label == "best_asset_valid":
            return bool(candidate["asset_valid"]) and not bool(current["asset_valid"])
        return apex_key(candidate) < apex_key(current)

    def _write(self, label: str, record: dict) -> None:
        destination = self.root / f"{label}.json"
        temporary = destination.with_name(destination.name + ".tmp")
        value = dict(record)
        value["promotion"] = label
        value["generation"] = int(self.records.get(label, {}).get("generation", 0)) + 1
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(self.root)
        self.records[label] = value

    def consider(self, record: dict) -> tuple[str, ...]:
        if not _finite_metrics(record) or not record.get("checkpoint"):
            raise ValueError("validation result is incomplete or nonfinite")
        promoted = []
        for label in LABELS:
            if label in {"best_asset_valid", "best_apex"} and not bool(record["asset_valid"]):
                continue
            if self._better(label, record, self.records.get(label)):
                self._write(label, record)
                promoted.append(label)
        return tuple(promoted)

    def resolve(self, label: str) -> Path:
        if label not in LABELS:
            raise ValueError(f"unknown promotion {label}")
        record = self.records.get(label)
        if record is None:
            path = self.root / f"{label}.json"
            if not path.is_file():
                raise FileNotFoundError(f"promotion {label} does not exist")
            record = json.loads(path.read_text(encoding="utf-8"))
        return Path(record["checkpoint"])

    def restore(self, records: dict[str, dict]) -> None:
        """Restore reference-only promotion state from a continuation snapshot."""
        unknown = set(records) - set(LABELS)
        if unknown:
            raise ValueError(f"checkpoint contains unknown promotions: {sorted(unknown)}")
        for label, record in records.items():
            if not record.get("checkpoint") or int(record.get("global_step", -1)) < 0:
                raise ValueError(f"checkpoint promotion {label} is incomplete")
            if label in self.records and int(self.records[label].get("generation", 0)) >= int(
                record.get("generation", 0)
            ):
                continue
            destination = self.root / f"{label}.json"
            temporary = destination.with_name(destination.name + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            _fsync_directory(self.root)
            self.records[label] = dict(record)
