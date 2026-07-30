"""Minimal complete distributed execution path used by launch and validation."""

from __future__ import annotations

import time

import torch

from ..distributed.global_cores import synchronize_global_cores
from ..distributed.halo_adjoint import scatter_halo_adjoint
from ..distributed.halo_exchange import gather_halo
from ..distributed.scalar_reduction import global_sum
from .distributed_engine import DistributedEngine


def make_state(
    engine: DistributedEngine,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    device = torch.device("cuda", torch.cuda.current_device())
    nz, ny, nx = engine.spatial.local_shape_zyx
    batch = engine.config.batch_size
    gx = torch.arange(
        batch * nz * ny * nx * 16, device=device, dtype=torch.float32
    ).reshape(batch, nz, ny, nx, 16).contiguous()
    gx.mul_(1.0e-4)
    globals_ = (
        torch.ones((batch, 4, 16, 16), device=device),
        torch.ones((batch, 3, 16, 16), device=device),
        torch.ones((batch, 4, 16), device=device),
    )
    return gx, globals_


def execute_step(
    engine: DistributedEngine,
    gx: torch.Tensor | None = None,
    globals_: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, float]:
    device = torch.device("cuda", torch.cuda.current_device())
    if gx is None or globals_ is None:
        gx, globals_ = make_state(engine)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    extended = gather_halo(
        gx,
        engine.buffers.residual,
        engine.neighbors,
        group=engine.mesh.spatial_group,
        streams=engine.streams,
    )
    # Deterministic halo-complete health action for the launch entrypoint.
    local = (
        extended[:, 2:-2, 2:-2, 2:-2, :]
        + 0.05 * extended[:, 2:-2, 2:-2, 1:-3, :]
        + 0.05 * extended[:, 2:-2, 2:-2, 3:-1, :]
    ).contiguous()
    synchronize_global_cores(globals_, engine.mesh)
    cotangent = torch.zeros_like(extended)
    cotangent[:, 2:-2, 2:-2, 2:-2, :].copy_(local)
    adjoint = scatter_halo_adjoint(
        cotangent,
        engine.buffers.adjoint,
        engine.neighbors,
        group=engine.mesh.spatial_group,
    )
    energy = global_sum((adjoint.square().sum()), engine.mesh)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "step_seconds": elapsed,
        "energy": float(energy.item()),
        "peak_cuda_bytes": float(torch.cuda.max_memory_allocated(device)),
        "halo_bytes": float(engine.buffers.residual.communication_bytes),
    }
