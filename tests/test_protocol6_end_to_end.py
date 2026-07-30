import json
from pathlib import Path

import pytest

from second_jet_contact_measure.refactor.protocol6_transaction import (
    authorize_runtime,
    load_transaction,
)


ROOT = Path(__file__).resolve().parents[1]


def test_production_gate_and_explicit_refactor_authorization():
    ledger = json.loads((ROOT / "EXECUTION_STATE.json").read_text())
    transaction = load_transaction(ROOT)
    if ledger["integrity_state"] == "REFRACTOR_OPEN":
        with pytest.raises(RuntimeError):
            authorize_runtime(
                ROOT,
                None,
                purpose="unit production",
                production=True,
            )
        authorized = authorize_runtime(
            ROOT,
            transaction.transaction_id,
            purpose="unit validation",
        )
        assert authorized is not None
    else:
        assert ledger["integrity_state"] == "REFACTOR_SEALED"
        assert authorize_runtime(
            ROOT,
            None,
            purpose="unit production",
            production=True,
        ) is None
