"""Deterministic restoration of the Protocol 6 pretransaction snapshot."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tarfile

from .protocol6_transaction import load_transaction, sha256_file


def rollback_protocol6(root: str | Path, transaction_id: str) -> dict[str, object]:
    project = Path(root).resolve()
    transaction = load_transaction(project)
    if transaction.transaction_id != transaction_id:
        raise RuntimeError("rollback transaction identifier mismatch")
    if transaction.state not in {"REFRACTOR_OPEN", "REFRACTOR_OPEN_FAILED"}:
        raise RuntimeError("rollback is restricted to an open or failed transaction")
    manifest = transaction.rollback_manifest
    archive = Path(manifest["tracked_sources_archive"])
    if sha256_file(archive) != manifest["tracked_sources_archive_sha256"]:
        raise RuntimeError("rollback archive integrity mismatch")
    for relative, record in sorted(
        transaction.modified_files.items(), reverse=True
    ):
        if record.get("base_sha256") is None and relative != "EXECUTION_STATE.json":
            path = project / relative
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
    with tarfile.open(archive, "r") as handle:
        members = handle.getmembers()
        for member in members:
            target = (project / member.name).resolve()
            target.relative_to(project)
        handle.extractall(project, members=members)
    state_snapshot = Path(manifest["state_snapshot"])
    shutil.copy2(state_snapshot, project / "EXECUTION_STATE.json")
    contract_snapshot = Path(manifest["contracts_snapshot"])
    for source in sorted(contract_snapshot.glob("protocol*_contract.json")):
        shutil.copy2(source, project / "contracts" / source.name)
    return {
        "status": "rolled_back",
        "transaction_id": transaction_id,
        "restored_source_count": int(manifest["tracked_source_count"]),
        "base_state_file_hash": transaction.base_state_file_hash,
    }
