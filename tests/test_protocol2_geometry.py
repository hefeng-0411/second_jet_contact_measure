import torch

from second_jet_contact_measure.geometry.curvature_operator import (
    ambient_curvature_operator,
    ambient_operator_jvp,
    ambient_operator_vjp,
    curvature_geometry,
    shape_operator_jvp,
    shape_operator_vjp,
)
from second_jet_contact_measure.geometry.metric_normals import (
    metric_inner,
    metric_normal_jvp,
    metric_normal_vjp,
)
from second_jet_contact_measure.geometry.pointmap_jets import pointmap_jets


def _plane():
    rows, columns = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 9),
        torch.linspace(-1.0, 1.0, 11),
        indexing="ij",
    )
    points = torch.stack(
        (columns, rows, torch.zeros_like(columns)), dim=-1
    )[None, None]
    metric = torch.diag(torch.tensor([0.7, 1.3, 2.1])).unsqueeze(0)
    jets = pointmap_jets(points, torch.ones((1, 1), dtype=torch.bool))
    return jets, metric


def test_metric_normal_unit_and_orthogonality():
    jets, metric = _plane()
    geometry = curvature_geometry(jets, metric)
    valid = geometry.validity_mask
    norm = metric_inner(geometry.normals, geometry.normals, metric)
    orthogonal_u = metric_inner(geometry.normals, jets.tangent_u, metric)
    orthogonal_v = metric_inner(geometry.normals, jets.tangent_v, metric)
    assert float((norm[valid] - 1.0).abs().max()) < 1.0e-5
    assert float(orthogonal_u[valid].abs().max()) < 1.0e-6
    assert float(orthogonal_v[valid].abs().max()) < 1.0e-6


def test_ambient_curvature_annihilates_normal():
    jets, metric = _plane()
    geometry = curvature_geometry(jets, metric)
    residual = torch.einsum(
        "...ij,...j->...i", geometry.ambient_operator, geometry.normals
    )
    assert float(residual.abs().max()) < 1.0e-6
    assert float(geometry.mean_curvature.abs().max()) < 1.0e-6
    assert float(geometry.gaussian_curvature.abs().max()) < 1.0e-6


def test_metric_normal_jacobian_and_adjoint():
    z = torch.tensor([[0.3, -0.7, 1.1]], dtype=torch.float64)
    metric = torch.diag(torch.tensor([0.8, 1.4, 2.0], dtype=torch.float64))
    tangent = torch.tensor([[0.2, 0.4, -0.1]], dtype=torch.float64)
    cotangent = torch.tensor([[-0.5, 0.1, 0.9]], dtype=torch.float64)
    step = 1.0e-5

    def normalize(value):
        return value / torch.sqrt(
            torch.einsum("qi,ij,qj->q", value, metric, value)[:, None]
            + 1.0e-12
        )

    finite = (normalize(z + step * tangent) - normalize(z - step * tangent)) / (
        2.0 * step
    )
    analytical = metric_normal_jvp(z, metric, tangent)
    assert torch.allclose(analytical, finite, atol=2.0e-7, rtol=2.0e-7)
    adjoint = metric_normal_vjp(z, metric, cotangent)
    assert torch.allclose(
        (analytical * cotangent).sum(),
        (tangent * adjoint).sum(),
        atol=1.0e-10,
    )


def test_shape_operator_jacobian_and_adjoint():
    first = torch.tensor([[1.7, 0.2], [0.2, 1.1]], dtype=torch.float64)
    second = torch.tensor([[0.4, -0.1], [-0.1, 0.7]], dtype=torch.float64)
    delta_first = torch.tensor([[0.1, 0.03], [0.03, -0.2]], dtype=torch.float64)
    delta_second = torch.tensor([[-0.2, 0.05], [0.05, 0.12]], dtype=torch.float64)
    cotangent = torch.tensor([[0.3, -0.4], [0.8, 0.1]], dtype=torch.float64)
    step = 1.0e-5
    finite = (
        torch.linalg.solve(first + step * delta_first, second + step * delta_second)
        - torch.linalg.solve(first - step * delta_first, second - step * delta_second)
    ) / (2.0 * step)
    analytical = shape_operator_jvp(
        first, second, delta_first, delta_second
    )
    assert torch.allclose(analytical, finite, atol=2.0e-8, rtol=2.0e-8)
    gradient_first, gradient_second = shape_operator_vjp(
        first, second, cotangent
    )
    assert torch.allclose(
        (analytical * cotangent).sum(),
        (delta_first * gradient_first).sum()
        + (delta_second * gradient_second).sum(),
        atol=1.0e-10,
    )


def test_ambient_operator_jvp_vjp():
    generator = torch.Generator().manual_seed(9)
    frame = torch.randn((3, 2), generator=generator, dtype=torch.float64)
    shape = torch.randn((2, 2), generator=generator, dtype=torch.float64)
    metric = torch.diag(torch.tensor([0.8, 1.2, 1.6], dtype=torch.float64))
    delta_frame = torch.randn((3, 2), generator=generator, dtype=torch.float64)
    delta_shape = torch.randn((2, 2), generator=generator, dtype=torch.float64)
    delta_metric = torch.randn((3, 3), generator=generator, dtype=torch.float64)
    cotangent = torch.randn((3, 3), generator=generator, dtype=torch.float64)
    analytical = ambient_operator_jvp(
        frame,
        shape,
        metric,
        delta_frame,
        delta_shape,
        delta_metric,
    )
    step = 1.0e-6
    plus = ambient_curvature_operator(
        frame + step * delta_frame,
        shape + step * delta_shape,
        metric + step * delta_metric,
    )
    minus = ambient_curvature_operator(
        frame - step * delta_frame,
        shape - step * delta_shape,
        metric - step * delta_metric,
    )
    assert torch.allclose(analytical, (plus - minus) / (2 * step), atol=1.0e-8)
    gradients = ambient_operator_vjp(frame, shape, metric, cotangent)
    dual = sum(
        (delta * gradient).sum()
        for delta, gradient in zip(
            (delta_frame, delta_shape, delta_metric), gradients
        )
    )
    assert torch.allclose((analytical * cotangent).sum(), dual, atol=1.0e-9)
