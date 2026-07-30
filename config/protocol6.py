"""Protocol 6 execution mode and retained-intervention configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path


class DeterminismMode(str, Enum):
    STRICT = "strict_deterministic"
    THROUGHPUT = "throughput_optimized"


@dataclass(frozen=True)
class Protocol6Config:
    mode: DeterminismMode = DeterminismMode.STRICT
    prefetch_slots: int = 3
    io_workers: int = 2
    pinned_pool_slots: int = 3
    communication_arena_bytes: int = 64 * 1024 * 1024
    solver_workspace_bytes: int = 256 * 1024 * 1024
    evaluation_workspace_bytes: int = 512 * 1024 * 1024
    extraction_workspace_bytes: int = 512 * 1024 * 1024
    enable_manifest_cache: bool = True
    enable_single_scan_checkpoint_hashing: bool = False
    enable_cuda_graphs: bool = False
    enable_adaptive_quadrature: bool = False
    enable_adaptive_ranks: bool = False
    enable_multilevel_preconditioner: bool = False
    enable_foreach_optimizer: bool = False

    def validate(self) -> None:
        if self.mode not in {
            DeterminismMode.STRICT,
            DeterminismMode.THROUGHPUT,
        }:
            raise ValueError("Protocol 6 determinism mode is invalid")
        if min(
            self.prefetch_slots,
            self.io_workers,
            self.pinned_pool_slots,
            self.communication_arena_bytes,
            self.solver_workspace_bytes,
            self.evaluation_workspace_bytes,
            self.extraction_workspace_bytes,
        ) <= 0:
            raise ValueError("Protocol 6 capacities must be positive")
        if self.mode is DeterminismMode.STRICT and self.enable_cuda_graphs:
            raise ValueError(
                "strict deterministic mode requires eager execution"
            )


def load_protocol6_config(path: str | Path) -> Protocol6Config:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    protocol6 = values.get("protocol6", values)
    allowed = set(Protocol6Config.__dataclass_fields__)
    selected = {
        key: value for key, value in protocol6.items() if key in allowed
    }
    if "mode" in selected:
        selected["mode"] = DeterminismMode(selected["mode"])
    config = Protocol6Config(**selected)
    config.validate()
    return config
