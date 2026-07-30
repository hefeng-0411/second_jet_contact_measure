"""Compact cubic tensor-product B-splines and exact polynomial derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from ..errors import TensorLayoutError


@dataclass(frozen=True)
class BSplineSupport:
    """At-most-64 compact supports for spatial contacts.

    ``first`` stores ``[value, dx, dy, dz]``. ``second`` stores
    ``[dxx, dxy, dxz, dyy, dyz, dzz, Euclidean-Laplacian,
    metric-Laplacian]``.
    """

    indices: torch.Tensor
    values: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    lattice_shape: tuple[int, int, int]


def cubic_bspline_1d(argument: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate centered cardinal ``B3`` and its first two exact derivatives."""
    if not argument.dtype.is_floating_point:
        raise TensorLayoutError(
            f"tensor=argument; observed dtype={argument.dtype}; required floating"
        )
    absolute = argument.abs()
    inside_one = absolute < 1.0
    inside_two = (absolute >= 1.0) & (absolute < 2.0)
    value = torch.zeros_like(argument)
    first = torch.zeros_like(argument)
    second = torch.zeros_like(argument)
    value = torch.where(
        inside_one,
        (2.0 / 3.0) - argument.square() + 0.5 * absolute.pow(3),
        value,
    )
    value = torch.where(inside_two, (2.0 - absolute).pow(3) / 6.0, value)
    first = torch.where(
        inside_one,
        -2.0 * argument + 1.5 * argument * absolute,
        first,
    )
    first = torch.where(
        inside_two,
        -0.5 * argument.sign() * (2.0 - absolute).square(),
        first,
    )
    second = torch.where(inside_one, -2.0 + 3.0 * absolute, second)
    second = torch.where(inside_two, 2.0 - absolute, second)
    return value.contiguous(), first.contiguous(), second.contiguous()


def _axis_support(
    coordinates: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    spacing = 2.0 / (size - 1)
    lattice_coordinate = (coordinates + 1.0) / spacing
    unbounded = (
        torch.floor(lattice_coordinate).to(torch.int64)[:, None]
        - 1
        + torch.arange(4, device=coordinates.device, dtype=torch.int64)[None]
    )
    argument = lattice_coordinate[:, None] - unbounded.to(coordinates.dtype)
    value, first, second = cubic_bspline_1d(argument)
    return (
        unbounded.clamp(0, size - 1).to(torch.int32).contiguous(),
        value,
        (first / spacing).contiguous(),
        (second / (spacing * spacing)).contiguous(),
    )


def _expand_metric_inverse(
    metric_inverse: torch.Tensor | None,
    count: int,
    device: torch.device,
) -> torch.Tensor:
    if metric_inverse is None:
        return torch.eye(3, dtype=torch.float32, device=device).expand(
            count, 3, 3
        )
    metric = metric_inverse.to(device=device, dtype=torch.float32)
    if metric.shape == (3, 3):
        return metric.expand(count, 3, 3)
    if metric.shape != (count, 3, 3):
        raise TensorLayoutError(
            f"tensor=metric_inverse; observed shape={tuple(metric.shape)}; "
            f"required invariant=[3,3] or {(count, 3, 3)}"
        )
    return metric


@profile_range("P2 basis support")
def cubic_bspline_support(
    points: torch.Tensor,
    lattice_shape: tuple[int, int, int],
    *,
    metric_inverse: torch.Tensor | None = None,
    storage_dtype: torch.dtype = torch.bfloat16,
) -> BSplineSupport:
    """Construct compact 64-entry supports without a dense contact/lattice matrix.

    Boundary basis mass is deterministically merged into the nearest physical
    lattice index. This preserves partition of unity on the closed box while
    retaining exactly four one-dimensional polynomial evaluations per axis.
    """
    if points.ndim != 2 or points.shape[1] != 3 or not points.dtype.is_floating_point:
        raise TensorLayoutError(
            f"tensor=points; observed shape={tuple(points.shape)}, dtype={points.dtype}; "
            "required invariant=floating [Q,3]"
        )
    if len(lattice_shape) != 3 or any(size < 4 for size in lattice_shape):
        raise ValueError("lattice_shape must have three dimensions of size at least four")
    if storage_dtype not in {torch.bfloat16, torch.float32}:
        raise TensorLayoutError(
            f"field=storage_dtype; observed={storage_dtype}; required BF16 or FP32"
        )
    source = points.float().clamp(-1.0, 1.0)
    nx, ny, nz = lattice_shape
    ix, bx, dx, dxx = _axis_support(source[:, 0], nx)
    iy, by, dy, dyy = _axis_support(source[:, 1], ny)
    iz, bz, dz, dzz = _axis_support(source[:, 2], nz)
    ix_grid = ix[:, :, None, None].expand(-1, 4, 4, 4)
    iy_grid = iy[:, None, :, None].expand(-1, 4, 4, 4)
    iz_grid = iz[:, None, None, :].expand(-1, 4, 4, 4)
    linear = ((iz_grid * ny + iy_grid) * nx + ix_grid).reshape(-1, 64)
    bx_grid = bx[:, :, None, None]
    by_grid = by[:, None, :, None]
    bz_grid = bz[:, None, None, :]
    value = bx_grid * by_grid * bz_grid
    derivative_x = dx[:, :, None, None] * by_grid * bz_grid
    derivative_y = bx_grid * dy[:, None, :, None] * bz_grid
    derivative_z = bx_grid * by_grid * dz[:, None, None, :]
    derivative_xx = dxx[:, :, None, None] * by_grid * bz_grid
    derivative_xy = (
        dx[:, :, None, None] * dy[:, None, :, None] * bz_grid
    )
    derivative_xz = (
        dx[:, :, None, None] * by_grid * dz[:, None, None, :]
    )
    derivative_yy = bx_grid * dyy[:, None, :, None] * bz_grid
    derivative_yz = (
        bx_grid * dy[:, None, :, None] * dz[:, None, None, :]
    )
    derivative_zz = bx_grid * by_grid * dzz[:, None, None, :]
    components = [
        item.reshape(-1, 64).contiguous()
        for item in (
            value,
            derivative_x,
            derivative_y,
            derivative_z,
            derivative_xx,
            derivative_xy,
            derivative_xz,
            derivative_yy,
            derivative_yz,
            derivative_zz,
        )
    ]
    first = torch.stack(components[:4], dim=-1)
    hessian = torch.zeros(
        (points.shape[0], 64, 3, 3),
        dtype=torch.float32,
        device=points.device,
    )
    hessian[..., 0, 0] = components[4]
    hessian[..., 0, 1] = components[5]
    hessian[..., 1, 0] = components[5]
    hessian[..., 0, 2] = components[6]
    hessian[..., 2, 0] = components[6]
    hessian[..., 1, 1] = components[7]
    hessian[..., 1, 2] = components[8]
    hessian[..., 2, 1] = components[8]
    hessian[..., 2, 2] = components[9]
    euclidean_laplacian = torch.diagonal(
        hessian, dim1=-2, dim2=-1
    ).sum(dim=-1)
    metric = _expand_metric_inverse(
        metric_inverse, points.shape[0], points.device
    )
    metric_laplacian = torch.einsum(
        "qij,qsij->qs", metric, hessian
    )
    second = torch.stack(
        (
            components[4],
            components[5],
            components[6],
            components[7],
            components[8],
            components[9],
            euclidean_laplacian,
            metric_laplacian,
        ),
        dim=-1,
    )
    return BSplineSupport(
        linear.to(torch.int32).contiguous(),
        components[0].to(storage_dtype).contiguous(),
        first.to(storage_dtype).contiguous(),
        second.to(storage_dtype).contiguous(),
        lattice_shape,
    )
