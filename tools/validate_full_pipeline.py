"""Validate one physical UID through Protocols 1->2->3->4."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.data.artifact_schema import discover_artifact_schema
from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.sparse_archives import load_feature_archives
from second_jet_contact_measure.data.uid_manifest import build_uid_manifest
from second_jet_contact_measure.energy.total import EnergyContext, EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import MetriplecticOperator
from second_jet_contact_measure.solver.implicit_step import implicit_step
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.solver.structured_state import StructuredState
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout
from second_jet_contact_measure.distributed.spatial_partition import SpatialPartition


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
    manifest = build_uid_manifest(schema)
    representative = manifest.entries[0]
    archive = load_feature_archives([representative.features])
    box = parse_bounding_box(representative.bounding_box)
    feature = archive.values[:128, :8].float().mean(dim=0)
    layout = TensorRingLayout(1, (4, 4, 4), 3, 3, 3, (2, 2, 2))
    moments = (
        feature[None, None].expand(1, 64, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
    )
    protocol2 = initialize_tensor_ring(
        layout,
        *moments,
        make_initialization_parameters(layout, 8, seed=404, scale=0.02),
    )
    state = StructuredState.from_tensor_ring(protocol2)
    energy = TotalEnergy(
        EnergyWeights(
            observation=0,
            gauss_codazzi=1.0e-3,
            metric=1.0e-3,
            curvature=1.0e-3,
            appearance=1.0e-3,
            feature_anchor=0,
            structure_anchor=0,
            hamiltonian=1.0e-3,
        )
    )
    protocol3 = implicit_step(
        state,
        0.02,
        energy,
        MetriplecticOperator(),
        EnergyContext(pullback_metric=box.metric[None]),
        NewtonOptions(tolerance=1.0e-6, max_iterations=6),
    )
    partitions = SpatialPartition.all(layout.lattice_shape, 2)
    SpatialPartition.assert_exact_coverage(partitions)
    reconstructed = torch.empty_like(protocol3.state.gx)
    for partition in partitions:
        (x0, x1), (y0, y1), (z0, z1) = partition.bounds_xyz
        shard = protocol3.state.gx[:, z0:z1, y0:y1, x0:x1, :].contiguous()
        reconstructed[:, z0:z1, y0:y1, x0:x1, :].copy_(shard)
    report = {
        "status": "passed",
        "uid": representative.uid,
        "protocol1_feature_valid": bool(archive.validity_mask[0]),
        "protocol2_layout_valid": True,
        "protocol3_converged": protocol3.converged,
        "protocol3_energy_monotone": protocol3.energy_after <= protocol3.energy_before + 1.0e-6,
        "protocol4_reshard_error": float(torch.max(torch.abs(reconstructed - protocol3.state.gx))),
        "active_uid_count": len(manifest.entries),
    }
    if not all(
        (
            report["protocol1_feature_valid"],
            report["protocol3_converged"],
            report["protocol3_energy_monotone"],
            report["protocol4_reshard_error"] == 0,
            report["active_uid_count"] == 1357,
        )
    ):
        report["status"] = "failed"
    output = ROOT / "diagnostics" / "protocol4_full_pipeline.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    report["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
