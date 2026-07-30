from dataclasses import fields
import json

from second_jet_contact_measure.data.manifold_loader import Protocol1Batch
from second_jet_contact_measure.diagnostics.protocol_state import hash_file, read_state
from second_jet_contact_measure.refactor.protocol6_transaction import load_transaction


def test_protocol1_contract_compatibility(paths):
    root = paths.engine_root
    state = read_state(root / "EXECUTION_STATE.json")
    contract_path = root / "contracts" / "protocol1_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    lifecycle = (tuple(state["completed_protocols"]), state["active_protocol"])
    assert lifecycle in {
        ((1,), 2),
        ((1, 2), None),
        ((1, 2), 3),
        ((1, 2, 3), None),
        ((1, 2, 3), 4),
        ((1, 2, 3, 4), None),
        ((1, 2, 3, 4, 5), None),
        ((1, 2, 3, 4, 5), 6),
        ((1, 2, 3, 4, 5, 6), None),
    }
    assert state["protocol_status"]["1"] in {"complete", "complete_resealed"}
    if state["active_protocol"] == 2:
        assert state["protocol_status"]["2"] == "authorized"
        assert state["protocol_status"]["3"] == "locked"
    elif state["active_protocol"] is None and state["completed_protocols"] == [1, 2]:
        assert state["protocol_status"]["2"] in {"complete", "complete_resealed"}
        assert state["protocol_status"]["3"] == "awaiting_authorization"
    else:
        assert state["protocol_status"]["2"] in {"complete", "complete_resealed"}
        assert state["protocol_status"]["3"] in {
            "authorized",
            "complete",
            "complete_resealed",
        }
    assert state["interface_contracts"]["protocol1"]["sha256"] == hash_file(
        contract_path
    )
    assert contract["view_manifolds"]["full"]["view_count"] == 150
    assert contract["view_manifolds"]["conditioning"]["view_count"] == 24
    assert contract["view_manifolds"]["index_mapping_between_banks"] is None
    assert contract["coordinate_chart"]["full_and_conditioning_share_chart_per_uid"]
    names = {field.name for field in fields(Protocol1Batch)}
    assert {
        "box_metric",
        "image_jets_packed",
        "vggt_points_normalized",
        "ray_contact_positions_x",
        "features_coordinates",
        "features_positions_normalized",
        "features_values",
        "ss_coordinates",
        "ss_positions_normalized",
        "ss_values",
    } <= names


def test_protocol1_immutable_interface_hashes(paths):
    state = read_state(paths.engine_root / "EXECUTION_STATE.json")
    transaction = (
        load_transaction(paths.engine_root)
        if state.get("integrity_state") == "REFRACTOR_OPEN"
        else None
    )
    immutable = (
        "data/manifold_loader.py",
        "data/sparse_archives.py",
        "data/image_bank.py",
        "geometry/rays.py",
        "contracts/protocol1_contract.json",
    )
    for relative in immutable:
        expected = state["source_hashes"][relative]
        if transaction is not None and relative in transaction.modified_files:
            expected = transaction.modified_files[relative]["current_sha256"]
        assert expected == hash_file(paths.engine_root / relative)
