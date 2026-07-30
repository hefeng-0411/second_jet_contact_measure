import torch

from second_jet_contact_measure.contact.moments import stable_segmented_reduce
from second_jet_contact_measure.contact.reliability import (
    contact_reliability,
    reliability_jvp,
    reliability_vjp,
)


def test_reliability_weight_jacobian():
    raw = torch.tensor([[0.2, 0.7, 0.1], [0.3, 0.0, 0.4]], dtype=torch.float64)
    tangent = torch.tensor([[0.1, -0.2, 0.3], [-0.1, 0.2, 0.05]], dtype=torch.float64)
    cotangent = torch.tensor([[0.5, -0.1, 0.2], [0.4, 0.8, -0.2]], dtype=torch.float64)
    epsilon = 1.0e-6
    analytical = reliability_jvp(raw, tangent, epsilon=epsilon)
    step = 1.0e-5

    def normalize(value):
        return value / (epsilon + value.sum(dim=1, keepdim=True))

    finite = (normalize(raw + step * tangent) - normalize(raw - step * tangent)) / (
        2.0 * step
    )
    assert torch.allclose(analytical, finite, atol=1.0e-9, rtol=1.0e-9)
    adjoint = reliability_vjp(raw, cotangent, epsilon=epsilon)
    assert torch.allclose(
        (analytical * cotangent).sum(), (tangent * adjoint).sum(), atol=1.0e-10
    )


def test_contact_reliability_masks_and_normalization():
    shape = (2, 4)
    result = contact_reliability(
        torch.tensor([[1, 1, 0, 1], [1, 1, 1, 1]], dtype=torch.bool),
        torch.tensor([[1, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.bool),
        torch.ones(shape),
        torch.ones(shape),
        torch.ones(shape),
        epsilon=1.0e-8,
    )
    assert result.raw[0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert torch.allclose(result.normalized[0].sum(), torch.tensor(1.0))
    assert torch.count_nonzero(result.normalized[1]) == 0


def test_deterministic_sorted_segmented_reduction():
    segments = torch.tensor([2, 0, 2, 1, 0, 2], dtype=torch.int32)
    values = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    weights = torch.tensor([1.0, 0.5, 0.25, 2.0, 1.5, 0.75])
    first = stable_segmented_reduce(segments, values, weights, 3)
    second = stable_segmented_reduce(segments, values, weights, 3)
    assert torch.equal(first.numerator, second.numerator)
    assert torch.equal(first.mass, second.mass)
    expected_zero = values[[1, 4]] * weights[[1, 4], None]
    assert torch.equal(first.numerator[0], expected_zero.sum(dim=0))
