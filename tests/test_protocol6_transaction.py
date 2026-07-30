import json
from pathlib import Path

from second_jet_contact_measure.refactor.protocol6_transaction import (
    load_transaction,
    verify_transaction_scope,
)


ROOT = Path(__file__).resolve().parents[1]


def test_protocol6_transaction_matches_execution_ledger():
    transaction = load_transaction(ROOT)
    ledger = json.loads((ROOT / "EXECUTION_STATE.json").read_text())
    assert transaction.transaction_id == ledger["protocol6_transaction_id"]
    assert transaction.state in {"REFRACTOR_OPEN", "REFACTOR_SEALED"}
    scope = verify_transaction_scope(ROOT, transaction)
    assert scope["verified_unchanged"] + scope["reconciled_changes"] >= len(
        transaction.base_source_hashes
    )
