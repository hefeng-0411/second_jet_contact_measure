"""Explicit page-locked host allocation and asynchronous transfer."""

from __future__ import annotations

from typing import Sequence

import torch

from ..errors import PinnedMemoryError, TensorLayoutError
from ..profiling.nvtx import profile_range


@profile_range("P1 pinned staging")
def empty_pinned(
    shape: Sequence[int],
    dtype: torch.dtype,
    *,
    channels_last: bool = False,
) -> torch.Tensor:
    """Allocate a CPU pinned tensor with an explicit physical memory format."""
    memory_format = torch.channels_last if channels_last else torch.contiguous_format
    if channels_last and len(shape) != 4:
        raise TensorLayoutError(
            f"observed shape={tuple(shape)}; required invariant=rank four for channels_last"
        )
    try:
        tensor = torch.empty(
            tuple(shape),
            dtype=dtype,
            device="cpu",
            pin_memory=True,
            memory_format=memory_format,
        )
    except RuntimeError as exc:
        raise PinnedMemoryError(
            f"field=pinned allocation; observed={exc!s}; "
            "required invariant=CUDA-backed pin-memory allocator"
        ) from exc
    if not tensor.is_pinned():
        raise PinnedMemoryError(
            "field=pinned allocation; observed is_pinned=False; required invariant=True"
        )
    if channels_last and not tensor.is_contiguous(memory_format=torch.channels_last):
        raise PinnedMemoryError(
            f"field=pinned allocation; observed stride={tensor.stride()}; "
            "required invariant=channels_last"
        )
    return tensor


@profile_range("P1 H2D")
def asynchronous_to(
    tensor: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    channels_last: bool = False,
) -> torch.Tensor:
    """Transfer a pinned CPU tensor non-blockingly to one explicit CUDA device."""
    if tensor.device.type != "cpu" or not tensor.is_pinned():
        raise PinnedMemoryError(
            f"field=host tensor; observed device={tensor.device}, pinned={tensor.is_pinned()}; "
            "required invariant=pinned CPU"
        )
    target = torch.device(device)
    if target.type != "cuda":
        raise TensorLayoutError(
            f"field=device; observed={target}; required invariant=explicit CUDA device"
        )
    result = tensor.to(device=target, dtype=dtype, non_blocking=True)
    if channels_last:
        result = result.contiguous(memory_format=torch.channels_last)
    else:
        result = result.contiguous()
    return result
