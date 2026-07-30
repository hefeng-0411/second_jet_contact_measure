"""Immutable Protocol 1–4 registry and preflight verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


PRIOR_CONTRACT_HASHES = {
    "1": "4c36c09c2bf9edcec76d2b47a3afad869b721cf951a69d14767d13c3a469d33d",
    "2": "7c3d30e1209bca07402e89ce36542793094fad7aaf1cf5f70f361e689ece4c2f",
    "3": "ca11098f897d2e5bfa760c2fe683972021bdeba7471d9ff2fd31b26ab7b8fb3a",
    "4": "62b83d12a590c36668c48c5540847e6fa5e018a924340fa0a2ec87cc9c372ca4",
}


@dataclass(frozen=True)
class PriorStateVerification:
    root: Path
    contract_hashes: dict[str, str]
    source_files_verified: int
    reconstruction_report_hash: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_prior_state(
    root: str | Path,
    protocol6_transaction_id: str | None = None,
) -> PriorStateVerification:
    project = Path(root).resolve()
    ledger_path = project / "EXECUTION_STATE.json"
    ledger = json.loads(ledger_path.read_text())
    protocol6_open = (
        ledger.get("completed_protocols") == [1, 2, 3, 4, 5]
        and ledger.get("active_protocol") == 6
        and ledger.get("integrity_state") == "REFRACTOR_OPEN"
    )
    if protocol6_open:
        from ..refactor.protocol6_transaction import authorize_runtime

        transaction = authorize_runtime(
            project,
            protocol6_transaction_id,
            purpose="Protocol 6 validation runtime",
        )
        if transaction is None:
            raise RuntimeError("Protocol 6 transaction authorization is unavailable")
    else:
        if ledger.get("completed_protocols") != [1, 2, 3, 4]:
            raise RuntimeError("PROTOCOL STATE MISMATCH: completed_protocols")
        if ledger.get("active_protocol") is not None:
            raise RuntimeError("PROTOCOL STATE MISMATCH: active_protocol")
        statuses = ledger.get("protocol_status", {})
        if statuses != {str(number): "complete" for number in range(1, 5)}:
            raise RuntimeError("PROTOCOL STATE MISMATCH: protocol_status")
    observed_contracts = {
        str(number): sha256_file(
            project / "contracts" / f"protocol{number}_contract.json"
        )
        for number in range(1, 5)
    }
    if observed_contracts != PRIOR_CONTRACT_HASHES:
        raise RuntimeError(
            "PROTOCOL STATE MISMATCH: contract hashes "
            + json.dumps(observed_contracts, sort_keys=True)
        )
    source_hashes = ledger.get("source_hashes", {})
    mismatches: list[str] = []
    for relative, expected in sorted(source_hashes.items()):
        path = project / relative
        if not path.is_file():
            mismatches.append(f"{relative}:missing")
        else:
            actual = sha256_file(path)
            if actual != expected and not protocol6_open:
                mismatches.append(f"{relative}:{actual}!={expected}")
    if mismatches:
        raise RuntimeError("PROTOCOL STATE MISMATCH: " + ";".join(mismatches))
    report_path = project / "diagnostics" / "protocol4_full_pipeline.json"
    expected_report = ledger["test_results"]["protocol4_full_pipeline"]["report_sha256"]
    observed_report = sha256_file(report_path)
    report = json.loads(report_path.read_text())
    if observed_report != expected_report or report.get("status") != "passed":
        raise RuntimeError("PROTOCOL STATE MISMATCH: lower-level reconstruction")
    return PriorStateVerification(
        project,
        observed_contracts,
        len(source_hashes),
        observed_report,
    )
