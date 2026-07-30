"""Tensor metadata and boundary validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class TensorContract:
    """Serializable physical and logical metadata for one public tensor."""

    name: str
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    dtype: str
    device: str
    stride: tuple[int, ...]
    memory_format: str
    contiguous: bool
    coordinate_chart: str
    validity_mask: str | None
    later_ownership: str


def describe_tensor(
    name: str,
    tensor: torch.Tensor,
    logical_shape: Sequence[int] | None = None,
    coordinate_chart: str = "not-applicable",
    validity_mask: str | None = None,
    later_ownership: str = "batch-and-view partitionable; Protocol 4 ownership unset",
) -> TensorContract:
    """Describe any tensor without moving or copying it."""
    if tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        memory_format = "channels_last"
    elif tensor.is_contiguous():
        memory_format = "contiguous"
    else:
        memory_format = "strided"
    return TensorContract(
        name=name,
        logical_shape=tuple(tensor.shape if logical_shape is None else logical_shape),
        physical_shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        stride=tuple(tensor.stride()),
        memory_format=memory_format,
        contiguous=tensor.is_contiguous(),
        coordinate_chart=coordinate_chart,
        validity_mask=validity_mask,
        later_ownership=later_ownership,
    )


def require_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: Sequence[int | None],
    dtype: torch.dtype,
    device_type: str | None = None,
    contiguous: bool = True,
) -> None:
    """Validate shape, dtype, device, and canonical contiguous layout."""
    if tensor.ndim != len(shape) or any(
        expected is not None and observed != expected
        for observed, expected in zip(tensor.shape, shape)
    ):
        raise TensorLayoutError(
            f"tensor={name}; observed shape={tuple(tensor.shape)}; required shape={tuple(shape)}"
        )
    if tensor.dtype != dtype:
        raise TensorLayoutError(
            f"tensor={name}; observed dtype={tensor.dtype}; required dtype={dtype}"
        )
    if device_type is not None and tensor.device.type != device_type:
        raise TensorLayoutError(
            f"tensor={name}; observed device={tensor.device}; required device type={device_type}"
        )
    if contiguous and not tensor.is_contiguous():
        raise TensorLayoutError(
            f"tensor={name}; observed stride={tensor.stride()}; required invariant=contiguous"
        )
