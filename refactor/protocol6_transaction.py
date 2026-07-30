"""Transaction-scoped integrity controls for Protocol 6 maintenance."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable


OPEN_STATES = frozenset({"REFRACTOR_OPEN", "REFRACTOR_OPEN_FAILED"})
SEALED_STATE = "REFACTOR_SEALED"
TRANSACTION_RELATIVE_PATH = Path("refactor/protocol6_transaction.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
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
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Protocol6Transaction:
    root: Path
    transaction_id: str
    state: str
    base_state_file_hash: str
    base_contract_hashes: dict[str, str]
    base_source_hashes: dict[str, str]
    authorized_mutation_roots: tuple[str, ...]
    modified_files: dict[str, dict]
    rollback_manifest: dict
    record: dict

    @property
    def open(self) -> bool:
        return self.state in OPEN_STATES

    @property
    def sealed(self) -> bool:
        return self.state == SEALED_STATE

    def authorizes(self, relative: str | Path) -> bool:
        value = Path(relative)
        normalized = value.as_posix()
        first = value.parts[0] if value.parts else normalized
        return normalized in self.authorized_mutation_roots or first in {
            Path(root).parts[0] for root in self.authorized_mutation_roots
        }


def load_transaction(root: str | Path) -> Protocol6Transaction:
    project = Path(root).resolve()
    path = project / TRANSACTION_RELATIVE_PATH
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("protocol") != 6:
        raise RuntimeError("transaction record does not identify Protocol 6")
    transaction_id = value.get("transaction_id")
    if not isinstance(transaction_id, str) or not transaction_id:
        raise RuntimeError("transaction identifier is missing")
    state = value.get("state")
    if state not in OPEN_STATES | {SEALED_STATE, "REFACTOR_VALIDATED"}:
        raise RuntimeError(f"unsupported Protocol 6 transaction state: {state!r}")
    return Protocol6Transaction(
        project,
        transaction_id,
        state,
        value["base_state_file_hash"],
        dict(value["base_contract_hashes"]),
        dict(value["base_source_hashes"]),
        tuple(value["authorized_mutation_roots"]),
        dict(value["modified_files"]),
        dict(value["rollback_manifest"]),
        value,
    )


def authorize_runtime(
    root: str | Path,
    transaction_id: str | None,
    *,
    purpose: str,
    production: bool = False,
) -> Protocol6Transaction | None:
    project = Path(root).resolve()
    ledger = json.loads((project / "EXECUTION_STATE.json").read_text(encoding="utf-8"))
    integrity_state = ledger.get("integrity_state")
    if integrity_state not in OPEN_STATES:
        if transaction_id is not None:
            transaction = load_transaction(project)
            if transaction.transaction_id != transaction_id:
                raise RuntimeError("Protocol 6 transaction identifier mismatch")
            return transaction
        return None
    transaction = load_transaction(project)
    if production:
        raise RuntimeError(
            f"{purpose} is a production operation and is forbidden during "
            f"{integrity_state}"
        )
    if transaction_id != transaction.transaction_id:
        raise RuntimeError(
            f"{purpose} requires --protocol6-refactor-transaction "
            f"{transaction.transaction_id}"
        )
    if ledger.get("protocol6_transaction_id") != transaction.transaction_id:
        raise RuntimeError("execution ledger and transaction identifier differ")
    verify_transaction_scope(project, transaction)
    return transaction


def verify_transaction_scope(
    root: str | Path,
    transaction: Protocol6Transaction | None = None,
) -> dict[str, int]:
    project = Path(root).resolve()
    value = transaction or load_transaction(project)
    verified = 0
    reconciled = 0
    for relative, expected in sorted(value.base_source_hashes.items()):
        path = project / relative
        if not path.is_file():
            record = value.modified_files.get(relative)
            if record is None or record.get("current_sha256") is not None:
                raise RuntimeError(f"unregistered missing source: {relative}")
            reconciled += 1
            continue
        observed = sha256_file(path)
        if observed == expected:
            verified += 1
            continue
        record = value.modified_files.get(relative)
        if record is None:
            raise RuntimeError(f"unregistered source mutation: {relative}")
        if record.get("current_sha256") != observed:
            raise RuntimeError(f"stale transaction hash for source: {relative}")
        if not value.authorizes(relative):
            raise RuntimeError(f"source mutation is outside authorized scope: {relative}")
        reconciled += 1
    for relative, record in sorted(value.modified_files.items()):
        if relative in value.base_source_hashes or relative == "EXECUTION_STATE.json":
            continue
        path = project / relative
        expected = record.get("current_sha256")
        if expected is None:
            if path.exists():
                raise RuntimeError(f"registered removal still exists: {relative}")
        elif not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"registered new source hash mismatch: {relative}")
        if not value.authorizes(relative):
            raise RuntimeError(f"new source is outside authorized scope: {relative}")
        reconciled += 1
    return {"verified_unchanged": verified, "reconciled_changes": reconciled}


def register_modified_files(
    root: str | Path,
    relative_paths: Iterable[str | Path],
    *,
    reason: str,
) -> str:
    project = Path(root).resolve()
    transaction_path = project / TRANSACTION_RELATIVE_PATH
    transaction = load_transaction(project)
    if transaction.state != "REFRACTOR_OPEN":
        raise RuntimeError("source registration requires REFRACTOR_OPEN")
    value = dict(transaction.record)
    modified = dict(value["modified_files"])
    for item in relative_paths:
        path = Path(item)
        if path.is_absolute():
            path = path.resolve().relative_to(project)
        relative = path.as_posix()
        if not transaction.authorizes(relative):
            raise RuntimeError(f"mutation is outside authorized scope: {relative}")
        physical = project / path
        current_hash = sha256_file(physical) if physical.is_file() else None
        modified[relative] = {
            "base_sha256": transaction.base_source_hashes.get(relative),
            "current_sha256": current_hash,
            "reason": reason,
        }
    value["modified_files"] = dict(sorted(modified.items()))
    return _atomic_json(transaction_path, value)


def update_transaction_record(
    root: str | Path,
    updates: dict,
    *,
    required_state: str = "REFRACTOR_OPEN",
) -> str:
    project = Path(root).resolve()
    path = project / TRANSACTION_RELATIVE_PATH
    transaction = load_transaction(project)
    if transaction.state != required_state:
        raise RuntimeError(
            f"transaction state {transaction.state} does not match {required_state}"
        )
    value = dict(transaction.record)
    value.update(updates)
    return _atomic_json(path, value)
