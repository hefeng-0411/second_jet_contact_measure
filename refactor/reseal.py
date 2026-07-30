"""Atomic Protocol 6 validation reconciliation and source-ledger resealing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..diagnostics.protocol_state import atomic_write_state
from .protocol6_transaction import (
    _atomic_json,
    load_transaction,
    sha256_file,
)


TRACKED_SUFFIXES = {".py", ".cpp", ".cu", ".cuh", ".toml", ".json", ".yaml", ".sh"}
EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
    "second_jet_contact_measure.egg-info",
    "snapshots",
}


def resealed_source_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(
        root.rglob("*"),
        key=lambda value: value.relative_to(root).as_posix().encode()
        if value != root
        else b"",
    ):
        if not path.is_file() or path.suffix not in TRACKED_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if EXCLUDED_PARTS.intersection(relative.parts):
            continue
        if relative in {
            Path("EXECUTION_STATE.json"),
            Path("refactor/protocol6_transaction.json"),
        }:
            continue
        if relative.parts[0] == "diagnostics" and path.suffix == ".json":
            continue
        result[relative.as_posix()] = sha256_file(path)
    return result


def reseal_protocol6(
    root: str | Path,
    transaction_id: str,
    *,
    validation_reports: dict[str, str | Path],
    build_artifact: str | Path,
) -> dict[str, object]:
    project = Path(root).resolve()
    transaction_path = project / "refactor" / "protocol6_transaction.json"
    transaction = load_transaction(project)
    if transaction.transaction_id != transaction_id:
        raise RuntimeError("reseal transaction identifier mismatch")
    if transaction.state != "REFRACTOR_OPEN":
        raise RuntimeError("reseal requires REFRACTOR_OPEN")
    reports = {
        name: json.loads(Path(path).read_text(encoding="utf-8"))
        for name, path in sorted(validation_reports.items())
    }
    failed = [
        name
        for name, value in reports.items()
        if value.get("status") != "passed"
    ]
    if failed:
        value = dict(transaction.record)
        value["state"] = "REFRACTOR_OPEN_FAILED"
        value["validation_results"] = {
            name: {
                "path": str(Path(validation_reports[name]).resolve()),
                "status": reports[name].get("status"),
            }
            for name in reports
        }
        _atomic_json(transaction_path, value)
        raise RuntimeError(f"Protocol 6 validation reports failed: {failed}")
    artifact = Path(build_artifact).resolve()
    if not artifact.is_file():
        raise FileNotFoundError(f"Protocol 6 build artifact is missing: {artifact}")
    contract_hashes = {
        f"protocol{number}": sha256_file(
            project / "contracts" / f"protocol{number}_contract.json"
        )
        for number in range(1, 7)
    }
    validated = dict(transaction.record)
    validated["state"] = "REFACTOR_VALIDATED"
    validated["validation_results"] = {
        name: {
            "path": str(Path(validation_reports[name]).resolve()),
            "sha256": sha256_file(Path(validation_reports[name])),
            "status": "passed",
        }
        for name in reports
    }
    validated["reconciled_contract_hashes"] = contract_hashes
    validated["build_artifacts"] = {
        str(artifact): sha256_file(artifact)
    }
    _atomic_json(transaction_path, validated)
    source_hashes = resealed_source_hashes(project)
    state_path = project / "EXECUTION_STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["completed_protocols"] = [1, 2, 3, 4, 5, 6]
    state["active_protocol"] = None
    state["awaiting_command"] = None
    state["protocol_status"] = {
        "1": "complete_resealed",
        "2": "complete_resealed",
        "3": "complete_resealed",
        "4": "complete_resealed",
        "5": "complete_resealed",
        "6": "complete",
    }
    state["system_status"] = "complete"
    state["integrity_state"] = "REFACTOR_SEALED"
    state["production_entrypoints_allowed"] = True
    state["source_hashes"] = source_hashes
    state["interface_contracts"] = {
        name: {
            "status": "emitted",
            "contract_version": (
                1 if name == "protocol6" else state["interface_contracts"][name].get(
                    "contract_version", 1
                )
            ),
            "path": str(
                project
                / "contracts"
                / f"{name}_contract.json"
            ),
            "sha256": digest,
        }
        for name, digest in contract_hashes.items()
    }
    state["protocol6_validation"] = validated["validation_results"]
    state["protocol6_build"] = validated["build_artifacts"]
    state_hash = atomic_write_state(state_path, state)
    sealed = dict(validated)
    sealed["state"] = "REFACTOR_SEALED"
    sealed["sealed_at_state_sha256"] = state_hash
    sealed["sealed_source_hash_count"] = len(source_hashes)
    transaction_hash = _atomic_json(transaction_path, sealed)
    return {
        "status": "passed",
        "transaction_state": "REFACTOR_SEALED",
        "transaction_sha256": transaction_hash,
        "state_sha256": state_hash,
        "source_hash_count": len(source_hashes),
        "contract_hashes": contract_hashes,
        "build_sha256": sha256_file(artifact),
    }
