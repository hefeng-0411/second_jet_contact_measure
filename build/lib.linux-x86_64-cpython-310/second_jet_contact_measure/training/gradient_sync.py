"""Ownership-aware direct NCCL gradient synchronization."""

from __future__ import annotations

import torch
import torch.distributed as dist

from .parameter_partition import ParameterPartition


def gradients_finite(partition: ParameterPartition) -> bool:
    return all(
        item.master.grad is None or bool(torch.isfinite(item.master.grad).all())
        for item in partition.all
    )


def synchronize_gradients(
    partition: ParameterPartition,
    *,
    view_group: object | None,
) -> None:
    partition.zero_padded_gradients()
    if dist.is_available() and dist.is_initialized():
        for item in partition.replicated:
            if item.master.grad is not None:
                dist.all_reduce(item.master.grad, op=dist.ReduceOp.SUM)
        for item in partition.spatial:
            if item.master.grad is not None:
                dist.all_reduce(
                    item.master.grad,
                    op=dist.ReduceOp.SUM,
                    group=view_group,
                )
    partition.assert_padded_gradients_zero()
    if not gradients_finite(partition):
        raise FloatingPointError("synchronized gradients contain nonfinite values")


def accumulate_gradient(
    accumulator: torch.Tensor,
    gradient: torch.Tensor,
    *,
    valid_count: torch.Tensor | float,
) -> None:
    count = torch.as_tensor(
        valid_count,
        dtype=torch.float32,
        device=gradient.device,
    )
    accumulator.add_(gradient.float() * count)
