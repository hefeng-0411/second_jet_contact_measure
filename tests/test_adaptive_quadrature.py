import torch

from second_jet_contact_measure.optimization.adaptive_quadrature import (
    adaptive_ray_quadrature,
)


def test_adaptive_quadrature_is_packed_deterministic_and_accurate():
    centers = torch.zeros((2, 3))
    directions = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
    intervals = torch.tensor([[0.0, 1.0], [0.0, 2.0]])
    first = adaptive_ray_quadrature(
        lambda depth, ray: depth.square(),
        centers,
        directions,
        intervals,
        tolerance=1.0e-6,
        max_levels=3,
    )
    second = adaptive_ray_quadrature(
        lambda depth, ray: depth.square(),
        centers,
        directions,
        intervals,
        tolerance=1.0e-6,
        max_levels=3,
    )
    assert torch.equal(first.ray_offsets, second.ray_offsets)
    assert torch.equal(first.sample_depths, second.sample_depths)
    for ray, expected in enumerate((1 / 3, 8 / 3)):
        start, stop = first.ray_offsets[ray : ray + 2]
        integral = torch.sum(
            first.sample_weights[start:stop]
            * first.sample_depths[start:stop].square()
        )
        assert abs(float(integral) - expected) < 1.0e-5
