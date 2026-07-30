"""Standalone deterministic numerical and prior-contract gates for Protocol 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from second_jet_contact_measure.basis.appearance import appearance_basis
from second_jet_contact_measure.basis.bspline import cubic_bspline_support
from second_jet_contact_measure.basis.curvature import curvature_basis
from second_jet_contact_measure.basis.spherical import real_spherical_harmonics
from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.diagnostics.protocol_state import hash_file, read_state
from second_jet_contact_measure.geometry.curvature_operator import curvature_geometry
from second_jet_contact_measure.geometry.metric_normals import metric_inner
from second_jet_contact_measure.geometry.pointmap_jets import pointmap_jets
from second_jet_contact_measure.tensor_ring.contraction import (
    RingBasisInputs,
    contract_log_density,
)
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def validate(paths: PathConfig) -> dict[str, object]:
    """Run compact reference gates without depending on Protocol 3 or 4."""
    failures: list[str] = []
    residuals: dict[str, float] = {}
    state = read_state(paths.engine_root / "EXECUTION_STATE.json")
    protocol1_contract = paths.engine_root / "contracts" / "protocol1_contract.json"
    lifecycle = (tuple(state.get("completed_protocols", [])), state.get("active_protocol"))
    if lifecycle not in {((1,), 2), ((1, 2), None)}:
        failures.append("Protocol 2 lifecycle is neither executing nor complete")
    if state["interface_contracts"]["protocol1"]["sha256"] != hash_file(
        protocol1_contract
    ):
        failures.append("Protocol 1 contract hash mismatch")
    if lifecycle == ((1, 2), None):
        protocol2_contract = (
            paths.engine_root / "contracts" / "protocol2_contract.json"
        )
        if state["interface_contracts"]["protocol2"]["sha256"] != hash_file(
            protocol2_contract
        ):
            failures.append("Protocol 2 contract hash mismatch")
    generator = torch.Generator().manual_seed(101)
    points = 1.8 * torch.rand((128, 3), generator=generator) - 0.9
    support = cubic_bspline_support(
        points, (8, 8, 8), storage_dtype=torch.float32
    )
    residuals["bspline_partition"] = float(
        (support.values.sum(dim=1) - 1.0).abs().max()
    )
    rows, columns = torch.meshgrid(
        torch.linspace(-0.8, 0.8, 8),
        torch.linspace(-0.8, 0.8, 8),
        indexing="ij",
    )
    pointmap = torch.stack(
        (columns, rows, 0.1 * (columns.square() + rows.square())), dim=-1
    )[None, None]
    metric = torch.diag(torch.tensor([0.7, 1.1, 1.6]))[None]
    geometry = curvature_geometry(
        pointmap_jets(pointmap, torch.ones((1, 1), dtype=torch.bool)), metric
    )
    valid = geometry.validity_mask
    normal_norm = metric_inner(geometry.normals, geometry.normals, metric)
    residuals["metric_normal_unit"] = float(
        (normal_norm[valid] - 1.0).abs().max()
    )
    bn = torch.einsum(
        "...ij,...j->...i", geometry.ambient_operator, geometry.normals
    )
    residuals["curvature_normal_null"] = float(bn.abs().max())
    layout = TensorRingLayout(1, (8, 8, 8), 4, 3, 4, (5, 6, 7))
    feature_dimension = 12
    moments = (
        torch.randn((1, 512, feature_dimension), generator=generator),
        torch.randn((1, 4, feature_dimension), generator=generator),
        torch.randn((1, 3, feature_dimension), generator=generator),
        torch.randn((1, 4, feature_dimension), generator=generator),
    )
    parameters = make_initialization_parameters(
        layout, feature_dimension, seed=19, scale=0.1
    )
    ring = initialize_tensor_ring(layout, *moments, parameters)
    query_count = 16
    inputs = RingBasisInputs(
        torch.zeros(query_count, dtype=torch.int64),
        cubic_bspline_support(
            points[:query_count], layout.lattice_shape, storage_dtype=torch.float32
        ),
        real_spherical_harmonics(
            torch.nn.functional.normalize(
                torch.randn((query_count, 3), generator=generator), dim=1
            ),
            1,
        ),
        curvature_basis(
            torch.randn(query_count, generator=generator),
            torch.randn(query_count, generator=generator),
            1,
        ),
        appearance_basis(
            torch.randn((query_count, 3), generator=generator), 4
        ),
    )
    log_density = contract_log_density(ring, inputs).log_density
    residuals["ring_nonfinite_count"] = float(
        (~torch.isfinite(log_density)).sum()
    )
    bounds = {
        "bspline_partition": 1.0e-5,
        "metric_normal_unit": 1.0e-5,
        "curvature_normal_null": 1.0e-5,
        "ring_nonfinite_count": 0.0,
    }
    for name, bound in bounds.items():
        if residuals[name] > bound:
            failures.append(
                f"{name} residual {residuals[name]} exceeds {bound}"
            )
    return {
        "status": "passed" if not failures else "failed",
        "residuals": residuals,
        "failures": failures,
        "dense_joint_materialized": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    report = validate(paths)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
