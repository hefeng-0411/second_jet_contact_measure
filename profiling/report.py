"""Deterministic profile ranking and atomic report persistence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def ranked_records(
    records: list[dict],
    value_key: str,
    *,
    name_key: str = "name",
) -> list[dict]:
    return sorted(
        records,
        key=lambda value: (
            -float(value.get(value_key, 0.0)),
            str(value.get(name_key, "")),
        ),
    )


def atomic_profile_report(path: str | Path, report: dict) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_descriptor = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(payload).hexdigest()
