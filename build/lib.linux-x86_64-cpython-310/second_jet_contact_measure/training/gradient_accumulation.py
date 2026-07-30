"""Valid-count weighted gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GradientAccumulator:
    numerator: torch.Tensor
    valid_count: torch.Tensor

    @classmethod
    def allocate(
        cls,
        parameter: torch.Tensor,
    ) -> "GradientAccumulator":
        return cls(
            torch.zeros_like(parameter, dtype=torch.float32),
            torch.zeros((), device=parameter.device, dtype=torch.float64),
        )

    def add(self, gradient: torch.Tensor, valid_count: int | float) -> None:
        count = torch.as_tensor(
            valid_count,
            device=gradient.device,
            dtype=torch.float64,
        )
        if count < 0:
            raise ValueError("valid count must be nonnegative")
        self.numerator.add_(gradient.float() * count.float())
        self.valid_count.add_(count)

    def normalized(self) -> torch.Tensor:
        if self.valid_count <= 0:
            raise ValueError("cannot normalize an empty gradient accumulator")
        return self.numerator / self.valid_count.float()
