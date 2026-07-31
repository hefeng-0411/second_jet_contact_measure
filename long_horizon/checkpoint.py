"""Atomic, schema-validated checkpoints for exact long-horizon continuation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import torch


CHECKPOINT_SCHEMA_VERSION = 7


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return not value.dtype.is_floating_point or bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(item) for item in value)
    return True


def _cpu_copy(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone().contiguous()
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    return value


def write_long_checkpoint(
    root: str | Path,
    *,
    step: int,
    payload: dict,
) -> Path:
    if step < 0 or not _finite(payload):
        raise ValueError("checkpoint step or numerical payload is invalid")
    checkpoint_root = Path(root)
    name = f"step_{step:012d}"
    temporary = checkpoint_root / f"{name}.tmp"
    committed = checkpoint_root / name
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    if committed.exists():
        raise FileExistsError(f"checkpoint already exists: {committed}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    value = _cpu_copy(payload)
    value["checkpoint_schema_version"] = CHECKPOINT_SCHEMA_VERSION
    value["global_step"] = step
    payload_path = temporary / "payload.pt"
    with payload_path.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    manifest = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "global_step": step,
        "payload": "payload.pt",
        "payload_sha256": _sha256(payload_path),
        "status": "COMMITTED",
    }
    manifest_path = temporary / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    os.replace(temporary, committed)
    parent = os.open(checkpoint_root, os.O_RDONLY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    return committed


def load_long_checkpoint(path: str | Path, *, device: torch.device | str = "cpu") -> dict:
    source = Path(path)
    if source.name.endswith(".tmp"):
        raise ValueError("temporary checkpoint is not resumable")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMMITTED":
        raise ValueError("checkpoint manifest is not committed")
    if int(manifest.get("checkpoint_schema_version", -1)) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("checkpoint tensor schema is incompatible")
    payload_path = source / manifest["payload"]
    if _sha256(payload_path) != manifest["payload_sha256"]:
        raise IOError("checkpoint payload checksum mismatch")
    payload = torch.load(payload_path, map_location=device, weights_only=False)
    if int(payload.get("checkpoint_schema_version", -1)) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("checkpoint payload schema is incompatible")
    if int(payload.get("global_step", -1)) != int(manifest["global_step"]):
        raise ValueError("checkpoint step metadata is inconsistent")
    if not _finite(payload):
        raise FloatingPointError("checkpoint contains nonfinite tensors")
    required = {
        "parameters",
        "optimizer",
        "ema",
        "scheduler",
        "stream",
        "capacity",
        "terminal",
        "tensor_ring",
        "ray_quadrature",
        "spatial_lattice",
        "config",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"checkpoint payload missing continuation fields: {sorted(missing)}")
    parameters = payload["parameters"]
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("checkpoint parameter ownership is empty")
    if any(
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float32
        or not value.is_contiguous()
        for value in parameters.values()
    ):
        raise ValueError("checkpoint parameters must be contiguous FP32 tensors")
    optimizer = payload["optimizer"]
    first = optimizer.get("first_moments", {})
    second = optimizer.get("second_moments", {})
    shadow = payload["ema"].get("shadow", {})
    ownership = set(parameters)
    if set(first) != ownership or set(second) != ownership or set(shadow) != ownership:
        raise ValueError("checkpoint optimizer/EMA ownership differs from live parameters")
    for name, parameter in parameters.items():
        if any(value[name].shape != parameter.shape for value in (first, second, shadow)):
            raise ValueError(f"checkpoint continuation shape mismatch for {name}")
    if int(payload["optimizer"].get("step", -1)) < 0:
        raise ValueError("checkpoint optimizer step is invalid")
    if int(payload["scheduler"].get("step_number", -1)) < 0:
        raise ValueError("checkpoint scheduler step is invalid")
    if int(payload["stream"].get("cursor", -1)) < 0:
        raise ValueError("checkpoint dataset cursor is invalid")
    return payload
