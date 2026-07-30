import hashlib
import json
from pathlib import Path

from second_jet_contact_measure.diagnostics.protocol_state import hash_file, read_state
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def test_protocol1_and_2_contract_verification(paths):
    state = read_state(paths.engine_root / "EXECUTION_STATE.json")
    lifecycle = (tuple(state["completed_protocols"]), state["active_protocol"])
    assert lifecycle in {
        ((1, 2), 3),
        ((1, 2, 3), None),
        ((1, 2, 3), 4),
        ((1, 2, 3, 4), None),
        ((1, 2, 3, 4, 5), None),
        ((1, 2, 3, 4, 5), 6),
        ((1, 2, 3, 4, 5, 6), None),
    }
    for protocol in ("protocol1", "protocol2"):
        record = state["interface_contracts"][protocol]
        assert record["sha256"] == hash_file(Path(record["path"]))
    immutable = (
        "data/manifold_loader.py",
        "tensor_ring/layout.py",
        "tensor_ring/state.py",
        "tensor_ring/contraction.py",
        "contracts/protocol1_contract.json",
        "contracts/protocol2_contract.json",
    )
    for relative in immutable:
        assert state["source_hashes"][relative] == hash_file(
            paths.engine_root / relative
        )


def test_protocol2_physical_layout_is_preserved():
    layout = TensorRingLayout(1, (32, 32, 32), 16, 10, 16, (16, 16, 16))
    assert layout.core_shapes == {
        "Gx": (1, 32, 32, 32, 16),
        "Gn": (1, 16, 16, 16),
        "GB": (1, 10, 16, 16),
        "Ga": (1, 16, 16),
    }
    assert all(strides[-1] == 1 for strides in layout.core_strides.values())
