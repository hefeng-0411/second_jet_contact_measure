"""Deterministic tensor-ring fixtures for Protocol 6 validation."""

from __future__ import annotations

import torch

from second_jet_contact_measure.basis.appearance import appearance_basis
from second_jet_contact_measure.basis.bspline import cubic_bspline_support
from second_jet_contact_measure.basis.curvature import curvature_basis
from second_jet_contact_measure.basis.spherical import real_spherical_harmonics
from second_jet_contact_measure.tensor_ring.contraction import RingBasisInputs
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def ring_state_and_inputs(
    device: torch.device | str = "cpu",
):
    device_value = torch.device(device)
    layout = TensorRingLayout(1, (4, 4, 4), 4, 3, 4, (2, 2, 2))
    generator = torch.Generator().manual_seed(610)
    feature_dimension = 6
    moments = tuple(
        torch.randn(
            (1, dimension, feature_dimension),
            generator=generator,
        ).to(device_value)
        for dimension in (
            layout.spatial_dimension,
            layout.normal_dimension,
            layout.curvature_dimension,
            layout.appearance_dimension,
        )
    )
    parameters = make_initialization_parameters(
        layout,
        feature_dimension,
        seed=611,
        device=device_value,
        scale=0.05,
    )
    state = initialize_tensor_ring(layout, *moments, parameters)
    query_count = 32
    points = (
        1.8 * torch.rand((query_count, 3), generator=generator) - 0.9
    ).to(device_value)
    directions = torch.nn.functional.normalize(
        torch.randn((query_count, 3), generator=generator).to(device_value),
        dim=1,
    )
    inputs = RingBasisInputs(
        torch.zeros(query_count, dtype=torch.int64, device=device_value),
        cubic_bspline_support(points, layout.lattice_shape),
        real_spherical_harmonics(directions, 1),
        curvature_basis(
            torch.zeros(query_count, device=device_value),
            torch.zeros(query_count, device=device_value),
            1,
        ),
        appearance_basis(
            torch.randn(
                (query_count, 3), generator=generator
            ).to(device_value),
            layout.appearance_dimension,
        ),
    )
    return state, inputs
