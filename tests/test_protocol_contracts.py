import hashlib
import json
from pathlib import Path

from second_jet_contact_measure.orchestration.protocol_registry import PRIOR_CONTRACT_HASHES


ROOT = Path(__file__).resolve().parents[1]


def test_prior_contract_hashes_are_immutable():
    observed = {
        str(number): hashlib.sha256(
            (ROOT / "contracts" / f"protocol{number}_contract.json").read_bytes()
        ).hexdigest()
        for number in range(1, 5)
    }
    assert observed == PRIOR_CONTRACT_HASHES


def test_protocol5_contract_has_required_sections():
    value = json.loads((ROOT / "contracts" / "protocol5_contract.json").read_text())
    required = {
        "state_machine",
        "tensor_flow",
        "parameter_ownership",
        "objective",
        "gradient_synchronization",
        "optimizer",
        "checkpoint",
        "resharding",
        "evaluation",
        "metrics",
        "extraction",
        "trellis_output",
        "vggt_output",
        "gaussian_output",
        "mesh_output",
        "coordinate_retrofit",
        "entrypoints",
        "launch_configurations",
        "failure_consensus",
        "numerical_acceptance",
    }
    assert required <= set(value)


def test_protocol6_contract_has_required_sections():
    value = json.loads((ROOT / "contracts" / "protocol6_contract.json").read_text())
    required = {
        "transactional_refactor_state",
        "authorized_hash_override_scope",
        "rollback_contract",
        "resealing_procedure",
        "baseline_manifest",
        "profiling_contract",
        "retained_algorithmic_changes",
        "tensor_ring_gauge_contract",
        "rank_adaptation_contract",
        "quadrature_refinement_contract",
        "solver_refinement_contract",
        "preconditioner_contract",
        "asynchronous_io_contract",
        "memory_arena_contract",
        "communication_fusion_contract",
        "cuda_graph_contract",
        "evaluation_contract",
        "extraction_refinement_contract",
        "performance_gates",
        "quality_gates",
        "a6000_validation_matrix",
        "a100_migration_contract",
    }
    assert required <= set(value)
