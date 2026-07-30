from pathlib import Path

from second_jet_contact_measure.refactor.protocol6_transaction import load_transaction


ROOT = Path(__file__).resolve().parents[1]


def test_hash_override_is_transaction_and_path_scoped():
    transaction = load_transaction(ROOT)
    assert transaction.authorizes("runtime/async_pipeline.py")
    assert transaction.authorizes("contracts/protocol6_contract.json")
    assert not transaction.authorizes("../outside.py")
    assert not transaction.authorizes("/tmp/outside.py")
    for relative in transaction.modified_files:
        assert (
            relative == "EXECUTION_STATE.json"
            or transaction.authorizes(relative)
        )
