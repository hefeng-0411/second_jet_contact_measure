import math

import torch

from second_jet_contact_measure.anchors.cross_lattice import (
    compact_cross_lattice,
    wendland_c2,
    wendland_c2_gradient,
)
from second_jet_contact_measure.basis.curvature import (
    curvature_basis,
    curvature_basis_order,
)
from second_jet_contact_measure.basis.spherical import (
    real_spherical_harmonics,
    spherical_harmonic_order,
)


def test_spherical_basis_ordering():
    assert spherical_harmonic_order(2) == (
        (0, 0),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, -2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    )
    values = real_spherical_harmonics(torch.tensor([[0.0, 0.0, 1.0]]), 2)
    assert values.shape == (1, 9)
    assert torch.allclose(
        values[0, 0], torch.tensor(1.0 / math.sqrt(4.0 * math.pi))
    )


def test_curvature_basis_ordering():
    assert curvature_basis_order(3) == (
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
        (3, 0),
        (2, 1),
        (1, 2),
        (0, 3),
    )
    values = curvature_basis(
        torch.tensor([2.0]), torch.tensor([3.0]), 2
    )
    assert torch.equal(values, torch.tensor([[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]]))


def test_compact_anchor_kernel_gradient():
    delta = torch.tensor([[0.13, -0.21, 0.07]], dtype=torch.float64)
    metric = torch.diag(torch.tensor([0.7, 1.2, 1.8], dtype=torch.float64))
    analytical = wendland_c2_gradient(delta, metric, 0.8, epsilon=1.0e-16)
    step = 1.0e-5
    finite_columns = []
    for axis in range(3):
        perturbation = torch.zeros_like(delta)
        perturbation[:, axis] = step
        finite_columns.append(
            (
                wendland_c2(delta + perturbation, metric, 0.8)
                - wendland_c2(delta - perturbation, metric, 0.8)
            )
            / (2.0 * step)
        )
    finite = torch.stack(finite_columns, dim=1)
    assert torch.allclose(analytical, finite, atol=2.0e-5, rtol=2.0e-5)


def test_cross_lattice_is_compact_and_stably_ordered():
    left = torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.9, 0.9]])
    right = torch.tensor(
        [[0.1, 0.0, 0.0], [0.8, 0.9, 0.9], [-0.9, -0.9, -0.9]]
    )
    coupling = compact_cross_lattice(
        left, right, torch.eye(3), 0.3, left_chunk=1, right_chunk=2
    )
    assert coupling.left_indices.tolist() == [0, 1]
    assert coupling.right_indices.tolist() == [0, 1]
    assert (coupling.weights > 0).all()
