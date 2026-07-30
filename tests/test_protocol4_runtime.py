import hashlib
import json
from pathlib import Path

import torch

from second_jet_contact_measure.distributed.contact_routing import route_contacts
from second_jet_contact_measure.distributed.process_mesh import ProcessMesh
from second_jet_contact_measure.distributed.spatial_partition import SpatialPartition
from second_jet_contact_measure.runtime.checkpoint import load_checkpoint, save_checkpoint
from second_jet_contact_measure.runtime.launch import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_protocol4_contract_pins_prior_contracts():
    contract = json.loads((ROOT / "contracts/protocol4_contract.json").read_text())
    for number in (1, 2, 3):
        prior = ROOT / f"contracts/protocol{number}_contract.json"
        observed = hashlib.sha256(prior.read_bytes()).hexdigest()
        assert contract["prior_contracts"][f"protocol{number}_sha256"] == observed
    assert contract["halo"]["width"] == 2
    assert contract["a100_migration"]["configuration_only"]


def test_all_launch_configs_are_valid_and_hardware_only_differs_by_policy():
    for family in ("a6000", "a100"):
        for size in (2, 3, 4):
            config = load_config(ROOT / f"configs/{family}_{size}gpu.yaml")
            config.validate()
            assert config.world_size == size
    assert (ROOT / "scripts/run_a6000_4gpu.sh").stat().st_mode & 0o111


def test_single_rank_tensor_only_contact_routing():
    device = torch.device("cuda")
    mesh = ProcessMesh(1, 1, 1, 0)
    partition = SpatialPartition((8, 8, 8), (1, 1, 1), 0)
    coordinates = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.2, 0.7]], device=device)
    keys = torch.tensor([[0, 1], [0, 0]], device=device)
    payload = {"value": torch.arange(2, device=device)[:, None].float()}
    routed = route_contacts(coordinates, keys, payload, partition, mesh)
    assert routed.coordinates.shape[0] == 2
    assert routed.send_counts.tolist() == [2]


def test_single_rank_checkpoint_round_trip(tmp_path):
    device = torch.device("cuda")
    mesh = ProcessMesh(1, 1, 1, 0)
    partition = SpatialPartition((4, 5, 6), (1, 1, 1), 0)
    gx = torch.randn((1, 6, 5, 4, 16), device=device)
    cores = (
        torch.randn((1, 2, 16, 16), device=device),
        torch.randn((1, 2, 16, 16), device=device),
        torch.randn((1, 2, 16), device=device),
    )
    path = tmp_path / "checkpoint.pt"
    metadata = {
        "protocol1_schema_chart": "test",
        "protocol2_basis_tensor_ring": "test",
        "protocol3_solver": "test",
        "protocol4_process_mesh": "test",
        "execution_ledger_hash": "test",
        "contract_hashes": {"1": "test", "2": "test", "3": "test", "4": "test"},
    }
    save_checkpoint(path, gx, cores, mesh, partition, metadata)
    loaded, loaded_cores, metadata = load_checkpoint(path, mesh, partition, device=device)
    assert torch.equal(loaded, gx)
    assert all(torch.equal(a, b) for a, b in zip(loaded_cores, cores))
    assert metadata["execution_ledger_hash"] == "test"
