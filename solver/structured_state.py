"""Algebra over the four Protocol 2 physical core layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch

from ..errors import TensorLayoutError
from ..tensor_ring.layout import TensorRingLayout
from ..tensor_ring.state import TensorRingState


@dataclass(frozen=True)
class StructuredState:
    """FP32 state/vector whose cores are never concatenated in production."""

    layout: TensorRingLayout
    gx: torch.Tensor
    gn: torch.Tensor
    gb: torch.Tensor
    ga: torch.Tensor

    @property
    def cores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.gx, self.gn, self.gb, self.ga)

    @property
    def device(self) -> torch.device:
        return self.gx.device

    @property
    def dtype(self) -> torch.dtype:
        return self.gx.dtype

    def validate(self, *, require_fp32: bool = True) -> None:
        self.layout.validate()
        devices = {core.device for core in self.cores}
        dtypes = {core.dtype for core in self.cores}
        if len(devices) != 1 or len(dtypes) != 1:
            raise TensorLayoutError("structured cores must share one device and dtype")
        if require_fp32 and self.dtype != torch.float32:
            raise TensorLayoutError("Protocol 3 master state must be FP32")
        for (name, expected), core in zip(
            self.layout.core_shapes.items(), self.cores
        ):
            if core.shape != expected or not core.is_contiguous():
                raise TensorLayoutError(
                    f"tensor={name}; observed={tuple(core.shape)} contiguous="
                    f"{core.is_contiguous()}; required={expected} contiguous"
                )

    def masked(self) -> "StructuredState":
        masks = self.layout.padded_masks(self.device)
        return StructuredState(
            self.layout,
            (self.gx * masks["Gx"]).contiguous(),
            (self.gn * masks["Gn"]).contiguous(),
            (self.gb * masks["GB"]).contiguous(),
            (self.ga * masks["Ga"]).contiguous(),
        )

    def clone(self) -> "StructuredState":
        return map_state(torch.clone, self)

    def detach(self) -> "StructuredState":
        return map_state(torch.Tensor.detach, self)

    def requires_grad_(self, value: bool = True) -> "StructuredState":
        return StructuredState(
            self.layout,
            *(core.requires_grad_(value) for core in self.cores),
        )

    def to(self, *args, **kwargs) -> "StructuredState":
        return StructuredState(
            self.layout,
            *(core.to(*args, **kwargs).contiguous() for core in self.cores),
        )

    def to_tensor_ring(self) -> TensorRingState:
        """Create paired BF16 storage without changing authoritative masters."""
        masked = self.masked()
        return TensorRingState(
            self.layout,
            *(core.to(torch.bfloat16).contiguous() for core in masked.cores),
            *masked.cores,
        )

    @classmethod
    def from_tensor_ring(cls, state: TensorRingState) -> "StructuredState":
        state.validate()
        return cls(state.layout, *state.master_cores).masked()

    @classmethod
    def zeros(
        cls,
        layout: TensorRingLayout,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "StructuredState":
        return cls(
            layout,
            *(torch.zeros(shape, device=device, dtype=dtype) for shape in layout.core_shapes.values()),
        )


def map_state(
    function: Callable[[torch.Tensor], torch.Tensor], state: StructuredState
) -> StructuredState:
    return StructuredState(
        state.layout, *(function(core).contiguous() for core in state.cores)
    )


def map_states(
    function: Callable[..., torch.Tensor], *states: StructuredState
) -> StructuredState:
    if not states:
        raise ValueError("at least one structured state is required")
    layout = states[0].layout
    if any(state.layout != layout for state in states[1:]):
        raise TensorLayoutError("structured-state layouts must match")
    return StructuredState(
        layout,
        *(
            function(*(state.cores[index] for state in states)).contiguous()
            for index in range(4)
        ),
    )


def add(left: StructuredState, right: StructuredState) -> StructuredState:
    return map_states(torch.add, left, right)


def subtract(left: StructuredState, right: StructuredState) -> StructuredState:
    return map_states(torch.sub, left, right)


def scale(state: StructuredState, scalar: torch.Tensor | float) -> StructuredState:
    return map_state(lambda core: core * scalar, state)


def add_scaled(
    state: StructuredState,
    direction: StructuredState,
    scalar: torch.Tensor | float,
) -> StructuredState:
    return map_states(lambda x, y: x + scalar * y, state, direction)


def midpoint(left: StructuredState, right: StructuredState) -> StructuredState:
    return map_states(lambda x, y: 0.5 * (x + y), left, right)


def negate(state: StructuredState) -> StructuredState:
    return scale(state, -1.0)


def inner(
    left: StructuredState,
    right: StructuredState,
    *,
    validation_fp64: bool = False,
) -> torch.Tensor:
    if left.layout != right.layout:
        raise TensorLayoutError("structured-state layouts must match")
    accumulation_dtype = torch.float64 if validation_fp64 else torch.float32
    result = torch.zeros((), device=left.device, dtype=accumulation_dtype)
    for left_core, right_core in zip(left.cores, right.cores):
        result = result + torch.sum(
            left_core.to(accumulation_dtype) * right_core.to(accumulation_dtype)
        )
    return result


def norm(state: StructuredState, *, validation_fp64: bool = False) -> torch.Tensor:
    return torch.sqrt(
        torch.clamp(inner(state, state, validation_fp64=validation_fp64), min=0)
    )


def linear_combination(
    states: Iterable[StructuredState], coefficients: torch.Tensor
) -> StructuredState:
    state_list = tuple(states)
    if coefficients.ndim != 1 or coefficients.numel() != len(state_list):
        raise TensorLayoutError("linear-combination coefficients must match states")
    if not state_list:
        raise ValueError("linear combination needs at least one state")
    result = StructuredState.zeros(
        state_list[0].layout,
        device=state_list[0].device,
        dtype=state_list[0].dtype,
    )
    for index, state in enumerate(state_list):
        result = add_scaled(result, state, coefficients[index])
    return result.masked()


def from_cores(
    layout: TensorRingLayout,
    cores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> StructuredState:
    return StructuredState(layout, *(core.contiguous() for core in cores))
