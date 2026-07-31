"""Checkpoint manifest validation."""

from __future__ import annotations

from .schema import CHECKPOINT_VERSION


REQUIRED_MANIFEST_KEYS = {
    "checkpoint_version",
    "status",
    "step",
    "generation",
    "world_size",
    "process_grid",
    "lattice_shape",
    "checkpoint_schema_version",
    "files",
    "tensor_records",
}


def validate_manifest(manifest: dict) -> None:
    missing = REQUIRED_MANIFEST_KEYS - set(manifest)
    if missing:
        raise ValueError(f"checkpoint manifest missing keys {sorted(missing)}")
    if manifest["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ValueError("checkpoint version mismatch")
    if manifest["status"] != "COMMITTED":
        raise ValueError("checkpoint is not committed")
    if int(manifest["step"]) < 0 or int(manifest["generation"]) < 0:
        raise ValueError("checkpoint counters must be nonnegative")
    if int(manifest["checkpoint_schema_version"]) != CHECKPOINT_VERSION:
        raise ValueError("checkpoint schema version mismatch")
