"""Restarted deterministic GMRES over non-concatenated structured vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..profiling.nvtx import profile_range
from .structured_state import (
    StructuredState,
    add,
    add_scaled,
    inner,
    linear_combination,
    norm,
    scale,
    subtract,
)


LinearAction = Callable[[StructuredState], StructuredState]


@dataclass(frozen=True)
class GMRESResult:
    solution: StructuredState
    converged: bool
    iterations: int
    residual_norm: float
    residual_history: tuple[float, ...]


def _back_substitute(
    upper: torch.Tensor, right_hand_side: torch.Tensor, count: int
) -> torch.Tensor:
    solution = torch.zeros(
        count, dtype=upper.dtype, device=upper.device
    )
    for row in range(count - 1, -1, -1):
        remainder = right_hand_side[row]
        if row + 1 < count:
            remainder = remainder - torch.dot(
                upper[row, row + 1 : count], solution[row + 1 :]
            )
        diagonal = upper[row, row]
        if float(torch.abs(diagonal)) <= torch.finfo(upper.dtype).eps:
            raise RuntimeError("GMRES projected triangular factor is singular")
        solution[row] = remainder / diagonal
    return solution


@profile_range("P3 GMRES")
def gmres(
    action: LinearAction,
    right_hand_side: StructuredState,
    *,
    initial: StructuredState | None = None,
    tolerance: float = 1.0e-7,
    restart: int = 20,
    max_iterations: int = 80,
) -> GMRESResult:
    """Solve a matrix-free linear system with a fixed zero/random-free start."""
    if tolerance <= 0 or restart <= 0 or max_iterations <= 0:
        raise ValueError("GMRES thresholds and iteration limits must be positive")
    solution = (
        initial.clone()
        if initial is not None
        else StructuredState.zeros(
            right_hand_side.layout,
            device=right_hand_side.device,
            dtype=right_hand_side.dtype,
        )
    )
    rhs_norm = float(norm(right_hand_side))
    target = tolerance * max(torch.finfo(torch.float32).eps, rhs_norm)
    history: list[float] = []
    total_iterations = 0
    while total_iterations < max_iterations:
        residual = subtract(right_hand_side, action(solution))
        beta_tensor = norm(residual)
        beta = float(beta_tensor)
        history.append(beta)
        if beta <= target:
            return GMRESResult(
                solution.masked(), True, total_iterations, beta, tuple(history)
            )
        basis = [scale(residual, 1.0 / beta_tensor).masked()]
        cycle = min(restart, max_iterations - total_iterations)
        hessenberg = torch.zeros(
            (cycle + 1, cycle),
            dtype=torch.float32,
            device=right_hand_side.device,
        )
        projected_rhs = torch.zeros(
            cycle + 1, dtype=torch.float32, device=right_hand_side.device
        )
        projected_rhs[0] = beta_tensor.float()
        cosines: list[torch.Tensor] = []
        sines: list[torch.Tensor] = []
        used = cycle
        for column in range(cycle):
            candidate = action(basis[column])
            for row in range(column + 1):
                coefficient = inner(basis[row], candidate)
                hessenberg[row, column] = coefficient
                candidate = add_scaled(candidate, basis[row], -coefficient)
            next_norm = norm(candidate)
            hessenberg[column + 1, column] = next_norm
            if float(next_norm) > torch.finfo(torch.float32).eps:
                basis.append(scale(candidate, 1.0 / next_norm).masked())
            else:
                basis.append(
                    StructuredState.zeros(
                        right_hand_side.layout,
                        device=right_hand_side.device,
                    )
                )
            for row in range(column):
                upper = hessenberg[row, column].clone()
                lower = hessenberg[row + 1, column].clone()
                hessenberg[row, column] = (
                    cosines[row] * upper + sines[row] * lower
                )
                hessenberg[row + 1, column] = (
                    -sines[row] * upper + cosines[row] * lower
                )
            diagonal = hessenberg[column, column].clone()
            subdiagonal = hessenberg[column + 1, column].clone()
            magnitude = torch.hypot(diagonal, subdiagonal)
            if float(magnitude) <= torch.finfo(torch.float32).eps:
                cosine = torch.ones_like(magnitude)
                sine = torch.zeros_like(magnitude)
            else:
                cosine = diagonal / magnitude
                sine = subdiagonal / magnitude
            cosines.append(cosine)
            sines.append(sine)
            hessenberg[column, column] = (
                cosine * diagonal + sine * subdiagonal
            )
            hessenberg[column + 1, column] = 0.0
            rhs_entry = projected_rhs[column].clone()
            projected_rhs[column] = cosine * rhs_entry
            projected_rhs[column + 1] = -sine * rhs_entry
            total_iterations += 1
            estimated = float(torch.abs(projected_rhs[column + 1]))
            history.append(estimated)
            if estimated <= target:
                used = column + 1
                break
        coefficients = _back_substitute(
            hessenberg, projected_rhs, used
        )
        correction = linear_combination(basis[:used], coefficients)
        solution = add(solution, correction).masked()
        residual_norm = float(norm(subtract(right_hand_side, action(solution))))
        history.append(residual_norm)
        if residual_norm <= target:
            return GMRESResult(
                solution, True, total_iterations, residual_norm, tuple(history)
            )
    residual_norm = float(norm(subtract(right_hand_side, action(solution))))
    return GMRESResult(
        solution.masked(),
        residual_norm <= target,
        total_iterations,
        residual_norm,
        tuple(history),
    )
