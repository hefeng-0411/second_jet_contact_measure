import torch

from second_jet_contact_measure.basis.bspline import cubic_bspline_support


def _dense(support, component, lattice_count):
    result = torch.zeros(
        (support.indices.shape[0], lattice_count), dtype=torch.float32
    )
    result.scatter_add_(1, support.indices.to(torch.int64), component.float())
    return result


def test_cubic_bspline_partition_of_unity():
    generator = torch.Generator().manual_seed(3)
    points = torch.cat(
        (
            -torch.ones((1, 3)),
            torch.ones((1, 3)),
            2.0 * torch.rand((64, 3), generator=generator) - 1.0,
        )
    )
    support = cubic_bspline_support(
        points, (9, 8, 7), storage_dtype=torch.float32
    )
    residual = (support.values.sum(dim=1) - 1.0).abs().max()
    assert float(residual) < 1.0e-5
    assert support.indices.shape == (66, 64)
    assert support.first.shape == (66, 64, 4)
    assert support.second.shape == (66, 64, 8)


def test_cubic_bspline_derivative_finite_difference():
    points = torch.tensor(
        [[-0.71, -0.23, 0.34], [0.18, 0.47, -0.62]], dtype=torch.float32
    )
    shape = (7, 7, 7)
    lattice_count = 7**3
    support = cubic_bspline_support(points, shape, storage_dtype=torch.float32)
    step = 2.0e-4
    for axis in range(3):
        offset = torch.zeros_like(points)
        offset[:, axis] = step
        plus = cubic_bspline_support(
            points + offset, shape, storage_dtype=torch.float32
        )
        minus = cubic_bspline_support(
            points - offset, shape, storage_dtype=torch.float32
        )
        finite = (
            _dense(plus, plus.values, lattice_count)
            - _dense(minus, minus.values, lattice_count)
        ) / (2.0 * step)
        analytical = _dense(
            support, support.first[..., axis + 1], lattice_count
        )
        assert torch.allclose(analytical, finite, atol=2.0e-3, rtol=2.0e-3)
