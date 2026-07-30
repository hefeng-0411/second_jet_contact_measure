"""Atomic execution-ledger initialization, hashing, and persistence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Mapping

from ..errors import ProtocolStateError


INITIAL_STATE: dict[str, object] = {
    "engine": "second_jet_contact_measure",
    "execution_target": "codex-sol-extra-high",
    "development_environment": {
        "operating_system": "native-linux",
        "conda_environment": "trellis",
        "gpu_family": "NVIDIA RTX A6000",
        "minimum_gpu_count": 2,
        "maximum_gpu_count": 4,
    },
    "production_environment": {
        "operating_system": "native-linux",
        "gpu_family": "NVIDIA A100 80GB",
        "minimum_gpu_count": 2,
        "maximum_gpu_count": 4,
        "migration_mode": "one-to-one",
    },
    "roots": {
        "trellis": "/mnt/sda/hf/MVG/Base/TRELLIS",
        "vggt": "/mnt/sda/hf/MVG/Base/vggt",
        "meshfleet": "/mnt/sda/hf/MVG/Base/MeshFleet",
        "dataset": "/mnt/sda/hf/MVG/Base/dataset/c9028d206944a33af776f1b6967a6d82af385e97",
        "engine": "/mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure",
    },
    "completed_protocols": [],
    "active_protocol": 1,
    "awaiting_command": None,
    "protocol_status": {
        "1": "authorized",
        "2": "locked",
        "3": "locked",
        "4": "locked",
    },
    "artifact_schema_hashes": {},
    "source_hashes": {},
    "interface_contracts": {},
    "build_results": {},
    "test_results": {},
    "environment_report": {},
    "gpu_topology_report": {},
    "performance_results": {},
    "last_failure": None,
}


def hash_file(path: Path) -> str:
    """Compute SHA-256 using bounded reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(root: Path) -> dict[str, str]:
    """Hash every authorized Python, C++, CUDA, header, and build source."""
    suffixes = {".py", ".cpp", ".cu", ".cuh", ".toml", ".json"}
    generated_directories = {
        ".pytest_cache",
        "build",
        "dist",
        "second_jet_contact_measure.egg-info",
    }
    paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and (path.suffix in suffixes or path.name == "EXECUTION_STATE.json")
            and "__pycache__" not in path.parts
            and not generated_directories.intersection(path.parts)
        ),
        key=lambda path: str(path.relative_to(root)).encode(),
    )
    return {
        str(path.relative_to(root)): hash_file(path)
        for path in paths
        if path.name != "EXECUTION_STATE.json"
    }


def read_state(path: Path) -> dict[str, object]:
    """Read and minimally validate an existing execution ledger."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolStateError(
            f"artifact path={path!s}; observed={exc!s}; required invariant=valid ledger JSON"
        ) from exc
    if state.get("engine") != "second_jet_contact_measure":
        raise ProtocolStateError(
            f"artifact path={path!s}; field=engine; observed={state.get('engine')!r}; "
            "required invariant=second_jet_contact_measure"
        )
    return state


def atomic_write_state(path: Path, state: Mapping[str, object]) -> str:
    """Flush, fsync, and atomically rename deterministic ledger JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hash_file(path)
