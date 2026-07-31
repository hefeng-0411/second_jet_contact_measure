"""Minimal atomic continuation metadata for a training run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path


@dataclass
class RunMetadata:
    run_id: str
    global_step: int = 0
    epoch_equivalent: int = 0
    dataset_cursor: int = 0
    latest_checkpoint: str = ""
    best_energy_checkpoint: str = ""
    best_apex_checkpoint: str = ""
    capacity_profile: str = ""
    ema_updates: int = 0
    scheduler_step: int = 0
    validation_generation: int = 0

    def validate(self) -> None:
        if not self.run_id:
            raise ValueError("run_id is required")
        numeric = (
            self.global_step,
            self.epoch_equivalent,
            self.dataset_cursor,
            self.ema_updates,
            self.scheduler_step,
            self.validation_generation,
        )
        if min(numeric) < 0:
            raise ValueError("run metadata counters must be nonnegative")

    def write(self, path: str | Path) -> None:
        self.validate()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @classmethod
    def read(cls, path: str | Path) -> "RunMetadata":
        value = cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        value.validate()
        return value
