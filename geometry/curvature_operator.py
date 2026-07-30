"""Second fundamental form and ambient tangent-bundle curvature operators."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError
from .metric_normals import MetricNormals, broadcast_metric, metric_normals
from .pointmap_jets import PointMapJets


@dataclass(frozen=True)
class CurvatureGeometry:
    """Metric differential geometry derived from one normalized point map."""

    normals: torch.Tensor
    tangent_frame: torch.Tensor
    first_form: torch.Tensor
    second_form: torch.Tensor
    coordinate_shape_operator: torch.Tensor
    orthonormal_shape_operator: torch.Tensor
    ambient_operator: torch.Tensor
    mean_curvature: torch.Tensor
    gaussian_curvature: torch.Tensor
    validity_mask: torch.Tensor


def ambient_curvature_operator(
    tangent_frame: torch.Tensor,
    shape_operator: torch.Tensor,
    metric: torch.Tensor,
) -> torch.Tensor:
    """Lift a 2D orthonormal-frame operator to ``B=USU^T G``."""
    if tangent_frame.shape[-2:] != (3, 2) or shape_operator.shape[-2:] != (2, 2):
        raise TensorLayoutError(
            f"tensor=frame/operator; observed={tuple(tangent_frame.shape)}/"
            f"{tuple(shape_operator.shape)}; required [...,3,2]/[...,2,2]"
        )
    expanded_metric = broadcast_metric(metric, tangent_frame[..., 0])
    return torch.einsum(
        "...ia,...ab,...jb,...jk->...ik",
        tangent_frame,
        shape_operator,
        tangent_frame,
        expanded_metric,
    ).contiguous()


def curvature_geometry(
    jets: PointMapJets,
    metric: torch.Tensor,
    *,
    determinant_epsilon: float = 1.0e-10,
    normal_epsilon: float = 1.0e-12,
) -> CurvatureGeometry:
    """Compute first/second forms, shape operator, and curvature invariants."""
    normal_geometry: MetricNormals = metric_normals(
        jets.tangent_u,
        jets.tangent_v,
        metric,
        validity_mask=jets.validity_mask,
        determinant_epsilon=determinant_epsilon,
        normal_epsilon=normal_epsilon,
    )
    covariant_normal = normal_geometry.covariant_normals
    e = torch.einsum("...i,...i->...", covariant_normal, jets.second_uu)
    f = torch.einsum("...i,...i->...", covariant_normal, jets.second_uv)
    g3 = torch.einsum("...i,...i->...", covariant_normal, jets.second_vv)
    second_form = torch.stack(
        (torch.stack((e, f), dim=-1), torch.stack((f, g3), dim=-1)),
        dim=-2,
    )
    identity2 = torch.eye(
        2, dtype=torch.float32, device=second_form.device
    ).expand(second_form.shape)
    safe_first = torch.where(
        normal_geometry.validity_mask[..., None, None],
        normal_geometry.first_form,
        identity2,
    )
    coordinate_shape = torch.linalg.solve(safe_first, second_form)
    tangent_matrix = torch.stack((jets.tangent_u, jets.tangent_v), dim=-1)
    cholesky = torch.linalg.cholesky(safe_first)
    frame_coefficients = torch.linalg.inv(cholesky.transpose(-1, -2))
    tangent_frame = torch.einsum(
        "...ia,...ab->...ib", tangent_matrix, frame_coefficients
    )
    orthonormal_shape = torch.einsum(
        "...ia,...ij,...jb->...ab",
        frame_coefficients,
        second_form,
        frame_coefficients,
    )
    ambient = ambient_curvature_operator(tangent_frame, orthonormal_shape, metric)
    trace = torch.diagonal(ambient, dim1=-2, dim2=-1).sum(dim=-1)
    squared_trace = torch.diagonal(
        ambient @ ambient, dim1=-2, dim2=-1
    ).sum(dim=-1)
    mean = 0.5 * trace
    gaussian = 0.5 * (trace.square() - squared_trace)
    valid = normal_geometry.validity_mask & torch.isfinite(ambient).all(
        dim=(-2, -1)
    )
    matrix_mask = valid[..., None, None]
    vector_mask = valid[..., None]
    return CurvatureGeometry(
        (normal_geometry.normals * vector_mask).contiguous(),
        (tangent_frame * matrix_mask).contiguous(),
        (normal_geometry.first_form * matrix_mask).contiguous(),
        (second_form * matrix_mask).contiguous(),
        (coordinate_shape * matrix_mask).contiguous(),
        (orthonormal_shape * matrix_mask).contiguous(),
        (ambient * matrix_mask).contiguous(),
        (mean * valid).contiguous(),
        (gaussian * valid).contiguous(),
        valid.contiguous(),
    )


def shape_operator_jvp(
    first_form: torch.Tensor,
    second_form: torch.Tensor,
    delta_first: torch.Tensor,
    delta_second: torch.Tensor,
) -> torch.Tensor:
    """Apply ``δS=-g^-1(δg)g^-1b+g^-1δb`` exactly."""
    if not (
        first_form.shape
        == second_form.shape
        == delta_first.shape
        == delta_second.shape
    ) or first_form.shape[-2:] != (2, 2):
        raise TensorLayoutError("shape-operator JVP inputs must be equal [...,2,2]")
    inverse = torch.linalg.inv(first_form)
    shape = inverse @ second_form
    return (-inverse @ delta_first @ shape + inverse @ delta_second).contiguous()


def shape_operator_vjp(
    first_form: torch.Tensor,
    second_form: torch.Tensor,
    cotangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact VJP with respect to first and second forms."""
    if (
        first_form.shape != second_form.shape
        or first_form.shape != cotangent.shape
        or first_form.shape[-2:] != (2, 2)
    ):
        raise TensorLayoutError("shape-operator VJP inputs must be equal [...,2,2]")
    inverse = torch.linalg.inv(first_form)
    shape = inverse @ second_form
    gradient_second = inverse.transpose(-1, -2) @ cotangent
    gradient_first = (
        -inverse.transpose(-1, -2)
        @ cotangent
        @ shape.transpose(-1, -2)
    )
    return gradient_first.contiguous(), gradient_second.contiguous()


def ambient_operator_jvp(
    tangent_frame: torch.Tensor,
    shape_operator: torch.Tensor,
    metric: torch.Tensor,
    delta_frame: torch.Tensor,
    delta_shape: torch.Tensor,
    delta_metric: torch.Tensor,
) -> torch.Tensor:
    """Exact product-rule JVP of ``USU^T G``."""
    u, s, g = tangent_frame, shape_operator, metric
    du, ds, dg = delta_frame, delta_shape, delta_metric
    return (
        du @ s @ u.transpose(-1, -2) @ g
        + u @ ds @ u.transpose(-1, -2) @ g
        + u @ s @ du.transpose(-1, -2) @ g
        + u @ s @ u.transpose(-1, -2) @ dg
    ).contiguous()


def ambient_operator_vjp(
    tangent_frame: torch.Tensor,
    shape_operator: torch.Tensor,
    metric: torch.Tensor,
    cotangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact VJP of ``USU^T G`` for independent ``U,S,G`` inputs."""
    u, s, g, c = tangent_frame, shape_operator, metric, cotangent
    gradient_frame = (
        c @ g.transpose(-1, -2) @ u @ s.transpose(-1, -2)
        + g @ c.transpose(-1, -2) @ u @ s
    )
    gradient_shape = (
        u.transpose(-1, -2) @ c @ g.transpose(-1, -2) @ u
    )
    a = u @ s @ u.transpose(-1, -2)
    gradient_metric = a.transpose(-1, -2) @ c
    return (
        gradient_frame.contiguous(),
        gradient_shape.contiguous(),
        gradient_metric.contiguous(),
    )
