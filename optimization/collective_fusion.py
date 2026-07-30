"""Typed contiguous collective packing and exact unpacking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class PackedCollective:
    buffer: torch.Tensor
    offsets: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]


def pack_collective(tensors: list[torch.Tensor]) -> PackedCollective:
    if not tensors:
        raise ValueError("collective fusion requires at least one tensor")
    device = tensors[0].device
    dtype = tensors[0].dtype
    if any(value.device != device or value.dtype != dtype for value in tensors):
        raise ValueError("fused collective tensors must share device and dtype")
    if not dtype.is_floating_point:
        raise TypeError("fused collective tensors must be floating point")
    offsets = [0]
    flattened = []
    for value in tensors:
        flat = value.contiguous().view(-1)
        flattened.append(flat)
        offsets.append(offsets[-1] + flat.numel())
    return PackedCollective(
        torch.cat(flattened).contiguous(),
        tuple(offsets),
        tuple(tuple(value.shape) for value in tensors),
    )


def unpack_collective(packed: PackedCollective) -> tuple[torch.Tensor, ...]:
    return tuple(
        packed.buffer[
            packed.offsets[index] : packed.offsets[index + 1]
        ].reshape(shape)
        for index, shape in enumerate(packed.shapes)
    )


def fused_all_reduce(
    tensors: list[torch.Tensor],
    *,
    group: object | None = None,
    average: bool = False,
) -> tuple[torch.Tensor, ...]:
    packed = pack_collective(tensors)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed.buffer, op=dist.ReduceOp.SUM, group=group)
        if average:
            packed.buffer.div_(dist.get_world_size(group))
    return unpack_collective(packed)
