"""CUDA allocator snapshots and explicit memory-category accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import torch


CUDA_MEMORY_KEYS = (
    "allocated_bytes.all.current",
    "allocated_bytes.all.peak",
    "reserved_bytes.all.current",
    "reserved_bytes.all.peak",
    "inactive_split_bytes.all.current",
    "inactive_split_bytes.all.peak",
    "num_alloc_retries",
    "num_ooms",
)


def allocator_measurement(device: torch.device | str = "cuda") -> dict[str, int]:
    device_value = torch.device(device)
    if device_value.type != "cuda":
        return {key: 0 for key in CUDA_MEMORY_KEYS}
    stats = torch.cuda.memory_stats(device_value)
    return {key: int(stats.get(key, 0)) for key in CUDA_MEMORY_KEYS}


def write_memory_snapshot(
    path: str | Path,
    device: torch.device | str = "cuda",
) -> dict[str, object]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    device_value = torch.device(device)
    snapshot = (
        torch.cuda.memory_snapshot() if device_value.type == "cuda" else []
    )
    target.write_text(
        json.dumps(snapshot, default=str, separators=(",", ":")),
        encoding="utf-8",
    )
    return {
        "path": str(target),
        "segment_count": len(snapshot),
        "allocator": allocator_measurement(device_value),
    }


@dataclass
class MemoryCategories:
    limits: dict[str, int]
    current: dict[str, int] = field(default_factory=dict)
    peaks: dict[str, int] = field(default_factory=dict)

    def reserve(self, category: str, size_bytes: int) -> None:
        if category not in self.limits:
            raise KeyError(f"unknown memory category: {category}")
        if size_bytes < 0:
            raise ValueError("memory reservation must be nonnegative")
        proposed = self.current.get(category, 0) + size_bytes
        if proposed > self.limits[category]:
            raise MemoryError(
                f"{category} reservation {proposed} exceeds {self.limits[category]}"
            )
        self.current[category] = proposed
        self.peaks[category] = max(self.peaks.get(category, 0), proposed)

    def release(self, category: str, size_bytes: int) -> None:
        if size_bytes < 0 or size_bytes > self.current.get(category, 0):
            raise ValueError("memory release exceeds the active reservation")
        self.current[category] -= size_bytes

    def report(self) -> dict[str, dict[str, int]]:
        return {
            category: {
                "limit_bytes": limit,
                "current_bytes": self.current.get(category, 0),
                "peak_bytes": self.peaks.get(category, 0),
            }
            for category, limit in sorted(self.limits.items())
        }
