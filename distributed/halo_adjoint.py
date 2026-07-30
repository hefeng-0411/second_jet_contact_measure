"""Reverse z*->y*->x* halo scatter with additive owner accumulation."""

from __future__ import annotations

import torch

from .halo_buffers import HaloBuffers
from .halo_exchange import _communicate
from .neighbors import NeighborMap


def scatter_halo_adjoint(
    extended_gradient: torch.Tensor,
    buffers: HaloBuffers,
    neighbors: NeighborMap,
    *,
    group=None,
) -> torch.Tensor:
    """Apply the exact transpose of :func:`gather_halo` to an extended gradient."""
    if extended_gradient.shape != buffers.extended_z.shape:
        raise ValueError("extended adjoint shape does not match preallocated halo")
    width = buffers.width
    _, nz_ext, ny_ext, nx_ext, _ = extended_gradient.shape
    nz, ny, nx = nz_ext - 2 * width, ny_ext - 2 * width, nx_ext - 2 * width

    # z*: send halo gradients to their owners, receive contributions to owned faces.
    grad_y = extended_gradient[:, width : width + nz, :, :, :].clone()
    buffers.z.send_minus.copy_(extended_gradient[:, :width, :, :, :])
    buffers.z.send_plus.copy_(extended_gradient[:, width + nz :, :, :, :])
    _communicate(buffers.z, neighbors.for_axis("z"), group)
    if neighbors.z_minus is not None:
        grad_y[:, :width, :, :, :].add_(buffers.z.recv_minus)
    if neighbors.z_plus is not None:
        grad_y[:, -width:, :, :, :].add_(buffers.z.recv_plus)

    # y*: the staged y tensor includes the x halo.
    grad_x = grad_y[:, :, width : width + ny, :, :].clone()
    buffers.y.send_minus.copy_(grad_y[:, :, :width, :, :])
    buffers.y.send_plus.copy_(grad_y[:, :, width + ny :, :, :])
    _communicate(buffers.y, neighbors.for_axis("y"), group)
    if neighbors.y_minus is not None:
        grad_x[:, :, :width, :, :].add_(buffers.y.recv_minus)
    if neighbors.y_plus is not None:
        grad_x[:, :, -width:, :, :].add_(buffers.y.recv_plus)

    # x*: collapse the final staged dimension to the owned tensor.
    owned = grad_x[:, :, :, width : width + nx, :].clone().contiguous()
    buffers.x.send_minus.copy_(grad_x[:, :, :, :width, :])
    buffers.x.send_plus.copy_(grad_x[:, :, :, width + nx :, :])
    _communicate(buffers.x, neighbors.for_axis("x"), group)
    if neighbors.x_minus is not None:
        owned[:, :, :, :width, :].add_(buffers.x.recv_minus)
    if neighbors.x_plus is not None:
        owned[:, :, :, -width:, :].add_(buffers.x.recv_plus)
    return owned.contiguous()
