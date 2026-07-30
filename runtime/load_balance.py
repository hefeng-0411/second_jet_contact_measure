"""Checkpoint-boundary deterministic weighted spatial repartitioning."""

from __future__ import annotations

import torch


def weighted_axis_partitions(
    weights: torch.Tensor,
    shard_count: int,
) -> tuple[tuple[int, int], ...]:
    if weights.ndim != 1 or not weights.dtype.is_floating_point:
        raise TypeError("axis weights must be a floating one-dimensional tensor")
    if shard_count <= 0 or shard_count > weights.numel():
        raise ValueError("shard count is outside the axis extent")
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("axis weights must be finite and nonnegative")
    values = weights.double().cpu()
    total = float(values.sum())
    if total == 0:
        base, remainder = divmod(values.numel(), shard_count)
        sizes = [base + int(index < remainder) for index in range(shard_count)]
    else:
        prefix = torch.cumsum(values, dim=0)
        cuts = [0]
        for shard in range(1, shard_count):
            target = total * shard / shard_count
            lower = cuts[-1] + 1
            upper = values.numel() - (shard_count - shard)
            candidates = torch.arange(lower, upper + 1)
            distances = torch.abs(prefix[candidates - 1] - target)
            cut = int(candidates[int(torch.argmin(distances))])
            cuts.append(cut)
        cuts.append(values.numel())
        sizes = [cuts[index + 1] - cuts[index] for index in range(shard_count)]
    start = 0
    result = []
    for size in sizes:
        result.append((start, start + size))
        start += size
    if result[0][0] != 0 or result[-1][1] != weights.numel():
        raise RuntimeError("weighted partition does not cover the full axis")
    return tuple(result)


def imbalance_ratio(times: torch.Tensor, epsilon: float = 1.0e-12) -> float:
    if times.ndim != 1 or times.numel() == 0:
        raise ValueError("rank times must be nonempty and one-dimensional")
    if torch.any(times < 0) or not torch.isfinite(times).all():
        raise ValueError("rank times must be finite and nonnegative")
    return float(times.max() / (times.mean() + epsilon))
