"""Deterministic error-controlled extraction cells and asset conditioning."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable

import torch


@dataclass(frozen=True)
class ExtractionCell:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    level: int
    source_index: int


@dataclass(frozen=True)
class ExtractionRefinement:
    cells: tuple[ExtractionCell, ...]
    errors: tuple[float, ...]
    refined_parent_count: int


def _cell_points(cell: ExtractionCell, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lower = torch.tensor(cell.lower, dtype=torch.float32, device=device)
    upper = torch.tensor(cell.upper, dtype=torch.float32, device=device)
    selectors = torch.tensor(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        dtype=torch.float32,
        device=device,
    )
    corners = lower + selectors * (upper - lower)
    center = 0.5 * (lower + upper)
    return corners, center


def refine_extraction_cells(
    cells: list[ExtractionCell],
    field: Callable[[torch.Tensor], torch.Tensor],
    *,
    tolerance: float,
    max_level: int,
    epsilon: float = 1.0e-8,
    device: torch.device | str = "cpu",
) -> ExtractionRefinement:
    if tolerance < 0 or max_level < 0 or epsilon <= 0:
        raise ValueError("extraction-refinement controls are invalid")
    device_value = torch.device(device)
    queue = sorted(
        cells,
        key=lambda value: (value.source_index, value.level, value.lower),
    )
    accepted = []
    errors = []
    refined = 0
    while queue:
        cell = queue.pop(0)
        corners, center = _cell_points(cell, device_value)
        corner_values = field(corners).float()
        center_value = field(center[None]).float()[0]
        interpolated = corner_values.mean(dim=0)
        error = float(
            torch.linalg.vector_norm(center_value - interpolated)
            / (epsilon + torch.linalg.vector_norm(center_value))
        )
        if error > tolerance and cell.level < max_level:
            refined += 1
            midpoint = tuple(
                0.5 * (left + right)
                for left, right in zip(cell.lower, cell.upper)
            )
            children = []
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        lower = tuple(
                            cell.lower[axis]
                            if selector == 0
                            else midpoint[axis]
                            for axis, selector in enumerate((x, y, z))
                        )
                        upper = tuple(
                            midpoint[axis]
                            if selector == 0
                            else cell.upper[axis]
                            for axis, selector in enumerate((x, y, z))
                        )
                        children.append(
                            ExtractionCell(
                                lower,
                                upper,
                                cell.level + 1,
                                cell.source_index,
                            )
                        )
            queue = children + queue
        else:
            accepted.append(cell)
            errors.append(error)
    return ExtractionRefinement(tuple(accepted), tuple(errors), refined)


def condition_gaussian_covariances(
    covariances: torch.Tensor,
    *,
    sigma_minimum: float,
    sigma_maximum: float,
    condition_maximum: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if covariances.ndim != 3 or covariances.shape[-2:] != (3, 3):
        raise ValueError("Gaussian covariances must have shape [N,3,3]")
    if not 0 < sigma_minimum <= sigma_maximum or condition_maximum < 1:
        raise ValueError("Gaussian covariance bounds are invalid")
    symmetric = 0.5 * (covariances + covariances.transpose(-1, -2))
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric.float())
    minimum_variance = sigma_minimum**2
    maximum_variance = sigma_maximum**2
    clipped = eigenvalues.clamp(minimum_variance, maximum_variance)
    largest = clipped[:, -1:]
    clipped = torch.maximum(clipped, largest / condition_maximum)
    conditioned = torch.einsum(
        "nij,nj,nkj->nik", eigenvectors, clipped, eigenvectors
    ).contiguous()
    condition = clipped[:, -1] / clipped[:, 0]
    return conditioned, condition.contiguous()


def global_edge_id(
    uid: str,
    first_vertex: int,
    second_vertex: int,
    resolution_level: int,
) -> int:
    if min(first_vertex, second_vertex, resolution_level) < 0:
        raise ValueError("edge identifiers must be nonnegative")
    lower, upper = sorted((first_vertex, second_vertex))
    payload = f"{uid}:{lower}:{upper}:{resolution_level}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
