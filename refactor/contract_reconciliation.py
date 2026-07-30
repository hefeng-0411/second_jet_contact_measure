"""Fsync-and-rename reconciliation for Protocol 1–6 contracts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def reconcile_contracts(
    root: str | Path,
    contracts: dict[int, dict],
) -> dict[str, str]:
    project = Path(root).resolve()
    if sorted(contracts) != [1, 2, 3, 4, 5, 6]:
        raise ValueError("contract reconciliation requires Protocols 1 through 6")
    directory = project / "contracts"
    directory.mkdir(parents=True, exist_ok=True)
    staged: dict[int, Path] = {}
    payloads: dict[int, bytes] = {}
    try:
        for number, value in sorted(contracts.items()):
            destination = directory / f"protocol{number}_contract.json"
            if (
                destination.is_file()
                and json.loads(destination.read_text(encoding="utf-8")) == value
            ):
                payload = destination.read_bytes()
            else:
                payload = (
                    json.dumps(value, indent=2, sort_keys=True) + "\n"
                ).encode()
            decoded = json.loads(payload)
            if not isinstance(decoded, dict):
                raise TypeError(f"Protocol {number} contract must be a JSON object")
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".protocol{number}_contract.",
                suffix=".tmp",
                dir=directory,
            )
            temporary = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            if hashlib.sha256(temporary.read_bytes()).digest() != hashlib.sha256(
                payload
            ).digest():
                raise RuntimeError(f"Protocol {number} staged contract hash mismatch")
            staged[number] = temporary
            payloads[number] = payload
        for number, temporary in sorted(staged.items()):
            os.replace(
                temporary,
                directory / f"protocol{number}_contract.json",
            )
        directory_descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        for temporary in staged.values():
            if temporary.exists():
                temporary.unlink()
    return {
        f"protocol{number}": hashlib.sha256(payload).hexdigest()
        for number, payload in sorted(payloads.items())
    }
