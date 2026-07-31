"""Append-only committed-step trajectory persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path


class TrajectoryWriter:
    def __init__(self, run_root: str | Path) -> None:
        self.path = Path(run_root) / "trajectory.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict) -> None:
        encoded = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(descriptor, encoded.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
