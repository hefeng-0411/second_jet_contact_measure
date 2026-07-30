"""Nonduplicated global gradient norm and clipping."""

from __future__ import annotations

import torch
import torch.distributed as dist

from .parameter_partition import ParameterPartition


def global_gradient_norm(
    partition: ParameterPartition,
    *,
    world_rank: int,
    g_v: int,
) -> torch.Tensor:
    device = partition.all[0].master.device if partition.all else torch.device("cpu")
    squared = torch.zeros((), dtype=torch.float64, device=device)
    if world_rank == 0:
        for item in partition.replicated:
            if item.master.grad is not None:
                squared.add_(item.master.grad.double().square().sum())
    if g_v == 0:
        for item in partition.spatial:
            if item.master.grad is not None:
                squared.add_(item.master.grad.double().square().sum())
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(squared, op=dist.ReduceOp.SUM)
    return torch.sqrt(torch.clamp(squared, min=0)).float()


def clip_gradients(
    partition: ParameterPartition,
    norm: torch.Tensor,
    *,
    threshold: float,
    epsilon: float = 1.0e-12,
) -> torch.Tensor:
    if threshold <= 0:
        raise ValueError("gradient threshold must be positive")
    factor = torch.minimum(
        torch.ones((), device=norm.device),
        torch.as_tensor(threshold, device=norm.device) / (norm + epsilon),
    )
    for item in partition.all:
        if item.master.grad is not None:
            item.master.grad.mul_(factor)
    return factor
