"""Symmetric matrix-free two-level spatial preconditioner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
def restrict_full_weighting(value: torch.Tensor) -> torch.Tensor:
    if value.ndim != 5:
        raise ValueError("multilevel spatial tensor must have shape [B,C,D,H,W]")
    batch, channels, depth, height, width = value.shape
    if depth % 2 or height % 2 or width % 2:
        raise ValueError("two-level spatial extents must be even")
    return (
        value.reshape(
            batch,
            channels,
            depth // 2,
            2,
            height // 2,
            2,
            width // 2,
            2,
        )
        .mean(dim=(3, 5, 7))
        .contiguous()
    )


def prolong_trilinear(value: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    expected = tuple(2 * size for size in value.shape[-3:])
    if shape != expected:
        raise ValueError(
            f"adjoint prolongation requires doubled shape {expected}, observed {shape}"
        )
    return (
        value.repeat_interleave(2, dim=-3)
        .repeat_interleave(2, dim=-2)
        .repeat_interleave(2, dim=-1)
        .div(8)
        .contiguous()
    )


@dataclass(frozen=True)
class TwoLevelPreconditioner:
    diagonal: torch.Tensor
    coarse_diagonal: torch.Tensor
    smoothing_weight: float = 0.8

    def __post_init__(self) -> None:
        if self.diagonal.ndim != 5 or self.coarse_diagonal.ndim != 5:
            raise ValueError("preconditioner diagonals must be rank five")
        if torch.any(self.diagonal <= 0) or torch.any(self.coarse_diagonal <= 0):
            raise ValueError("preconditioner diagonals must be positive")
        if not 0 < self.smoothing_weight <= 1:
            raise ValueError("smoothing weight must lie in (0,1]")

    def apply(self, residual: torch.Tensor) -> torch.Tensor:
        if residual.shape != self.diagonal.shape:
            raise ValueError("preconditioner residual shape mismatch")
        smooth = self.smoothing_weight * residual / self.diagonal
        coarse_residual = restrict_full_weighting(residual)
        if coarse_residual.shape != self.coarse_diagonal.shape:
            raise ValueError("coarse preconditioner shape mismatch")
        coarse = coarse_residual / self.coarse_diagonal
        correction = prolong_trilinear(coarse, residual.shape[-3:])
        return (smooth + correction).contiguous()

    def symmetry_residual(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> float:
        left_value = torch.sum(left.double() * self.apply(right).double())
        right_value = torch.sum(self.apply(left).double() * right.double())
        return float(
            torch.abs(left_value - right_value)
            / (1 + torch.abs(left_value) + torch.abs(right_value))
        )
