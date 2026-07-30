import hashlib
import io
import json
from pathlib import Path
import tarfile

from second_jet_contact_measure.refactor.rollback import rollback_protocol6


def test_transaction_rollback_restores_original_bytes(tmp_path: Path):
    root = tmp_path / "engine"
    source = root / "src" / "value.py"
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n")
    state = root / "EXECUTION_STATE.json"
    state.write_text('{"engine":"second_jet_contact_measure"}\n')
    snapshot = root / "snapshot"
    snapshot.mkdir()
    state_snapshot = snapshot / "state.json"
    state_snapshot.write_bytes(state.read_bytes())
    contracts = snapshot / "contracts"
    contracts.mkdir()
    archive = snapshot / "sources.tar"
    with tarfile.open(archive, "w") as handle:
        handle.add(source, arcname="src/value.py")
    base_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    source.write_text("value = 2\n")
    new_source = root / "src" / "new.py"
    new_source.write_text("value = 3\n")
    transaction = {
        "protocol": 6,
        "state": "REFRACTOR_OPEN",
        "transaction_id": "unit-transaction",
        "base_state_file_hash": hashlib.sha256(
            state_snapshot.read_bytes()
        ).hexdigest(),
        "base_contract_hashes": {},
        "base_source_hashes": {"src/value.py": base_hash},
        "authorized_mutation_roots": ["src", "EXECUTION_STATE.json"],
        "modified_files": {
            "src/value.py": {
                "base_sha256": base_hash,
                "current_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            },
            "src/new.py": {
                "base_sha256": None,
                "current_sha256": hashlib.sha256(
                    new_source.read_bytes()
                ).hexdigest(),
            },
        },
        "validation_results": {},
        "rollback_manifest": {
            "tracked_sources_archive": str(archive),
            "tracked_sources_archive_sha256": hashlib.sha256(
                archive.read_bytes()
            ).hexdigest(),
            "tracked_source_count": 1,
            "state_snapshot": str(state_snapshot),
            "contracts_snapshot": str(contracts),
        },
    }
    record = root / "refactor" / "protocol6_transaction.json"
    record.parent.mkdir()
    record.write_text(json.dumps(transaction))
    result = rollback_protocol6(root, "unit-transaction")
    assert result["restored_source_count"] == 1
    assert source.read_text() == "value = 1\n"
    assert not new_source.exists()
