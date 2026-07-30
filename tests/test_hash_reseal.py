from pathlib import Path

from second_jet_contact_measure.refactor.reseal import resealed_source_hashes


ROOT = Path(__file__).resolve().parents[1]


def test_resealed_source_policy_excludes_mutable_transaction_artifacts():
    values = resealed_source_hashes(ROOT)
    assert "runtime/async_pipeline.py" in values
    assert "optimization/tensor_ring_gauge.py" in values
    assert "EXECUTION_STATE.json" not in values
    assert "refactor/protocol6_transaction.json" not in values
    assert not any("snapshots/" in name for name in values)
