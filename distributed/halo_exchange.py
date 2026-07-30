"""Staged x->y->z value halo gather using direct NCCL point-to-point operations."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist

from ..profiling.nvtx import annotated_range, profile_range
from .halo_buffers import AxisBuffers, HaloBuffers
from .neighbors import NeighborMap
from .streams import DistributedStreams


def _post_communication(
    axis: AxisBuffers,
    peers: tuple[int | None, int | None],
    group,
) -> list:
    if not dist.is_initialized():
        return []
    operations: list[dist.P2POp] = []
    minus, plus = peers
    if minus is not None:
        operations.append(dist.P2POp(dist.irecv, axis.recv_minus, minus, group))
        operations.append(dist.P2POp(dist.isend, axis.send_minus, minus, group))
    if plus is not None:
        operations.append(dist.P2POp(dist.irecv, axis.recv_plus, plus, group))
        operations.append(dist.P2POp(dist.isend, axis.send_plus, plus, group))
    if operations:
        return list(dist.batch_isend_irecv(operations))
    return []


def _communicate(
    axis: AxisBuffers,
    peers: tuple[int | None, int | None],
    group,
) -> None:
    for request in _post_communication(axis, peers, group):
        request.wait()


@profile_range("P4 halo pack")
def _pack_x(local: torch.Tensor, buffers: HaloBuffers) -> None:
    width = buffers.width
    buffers.x.send_minus.copy_(local[:, :, :, :width, :])
    buffers.x.send_plus.copy_(local[:, :, :, -width:, :])


@profile_range("P4 halo pack")
def _pack_y(extended: torch.Tensor, buffers: HaloBuffers) -> None:
    width = buffers.width
    buffers.y.send_minus.copy_(extended[:, :, :width, :, :])
    buffers.y.send_plus.copy_(extended[:, :, -width:, :, :])


@profile_range("P4 halo pack")
def _pack_z(extended: torch.Tensor, buffers: HaloBuffers) -> None:
    width = buffers.width
    buffers.z.send_minus.copy_(extended[:, :width, :, :, :])
    buffers.z.send_plus.copy_(extended[:, -width:, :, :, :])


def gather_halo(
    local: torch.Tensor,
    buffers: HaloBuffers,
    neighbors: NeighborMap,
    *,
    group=None,
    streams: DistributedStreams | None = None,
    interior_work: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Return a persistent extended tensor; the caller must not resize it."""
    if not local.is_cuda or not local.is_contiguous() or local.stride(-1) != 1:
        raise ValueError("local halo input must be contiguous CUDA storage")
    buffers.validate()
    width = buffers.width
    _, nz, ny, nx, _ = local.shape
    halo_stream = streams.halo if streams else torch.cuda.current_stream(local.device)
    compute_stream = streams.compute if streams else torch.cuda.current_stream(local.device)

    with torch.cuda.stream(halo_stream):
        buffers.extended_x.zero_()
        buffers.extended_x[:, :, :, width : width + nx, :].copy_(local)
        _pack_x(local, buffers)
        if streams:
            streams.pack_complete.record(halo_stream)
        with annotated_range("P4 halo communication"):
            requests = _post_communication(
                buffers.x, neighbors.for_axis("x"), group
            )
    # The callback executes only on the owned interior and may run while NCCL
    # progresses the x-face transfer on the dedicated halo stream.
    if interior_work is not None:
        with torch.cuda.stream(compute_stream):
            interior_work()
    with annotated_range("P4 halo communication"):
        for request in requests:
            request.wait()
    with torch.cuda.stream(halo_stream):
        with annotated_range("P4 halo unpack"):
            if neighbors.x_minus is not None:
                buffers.extended_x[:, :, :, :width, :].copy_(
                    buffers.x.recv_minus
                )
            if neighbors.x_plus is not None:
                buffers.extended_x[:, :, :, width + nx :, :].copy_(
                    buffers.x.recv_plus
                )
        buffers.extended_y.zero_()
        buffers.extended_y[:, :, width : width + ny, :, :].copy_(buffers.extended_x)
        _pack_y(buffers.extended_x, buffers)
        with annotated_range("P4 halo communication"):
            _communicate(buffers.y, neighbors.for_axis("y"), group)
        with annotated_range("P4 halo unpack"):
            if neighbors.y_minus is not None:
                buffers.extended_y[:, :, :width, :, :].copy_(
                    buffers.y.recv_minus
                )
            if neighbors.y_plus is not None:
                buffers.extended_y[:, :, width + ny :, :, :].copy_(
                    buffers.y.recv_plus
                )

        buffers.extended_z.zero_()
        buffers.extended_z[:, width : width + nz, :, :, :].copy_(buffers.extended_y)
        _pack_z(buffers.extended_y, buffers)
        with annotated_range("P4 halo communication"):
            _communicate(buffers.z, neighbors.for_axis("z"), group)
        with annotated_range("P4 halo unpack"):
            if neighbors.z_minus is not None:
                buffers.extended_z[:, :width, :, :, :].copy_(
                    buffers.z.recv_minus
                )
            if neighbors.z_plus is not None:
                buffers.extended_z[:, width + nz :, :, :, :].copy_(
                    buffers.z.recv_plus
                )
        if streams:
            streams.receive_complete.record(halo_stream)
            compute_stream.wait_event(streams.receive_complete)
    return buffers.extended_z
