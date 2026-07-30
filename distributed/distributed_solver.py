"""Deterministic distributed GMRES and Newton control."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .jacobian_actions import DistributedVector
from .process_mesh import ProcessMesh
from .scalar_reduction import distributed_inner, distributed_norm


def vector_add_scaled(
    left: DistributedVector, right: DistributedVector, scale: torch.Tensor | float
) -> DistributedVector:
    return DistributedVector(
        (left.gx + scale * right.gx).contiguous(),
        tuple(
            (a + scale * b).contiguous()
            for a, b in zip(left.global_cores, right.global_cores)
        ),
    )


def vector_scale(value: DistributedVector, scale: torch.Tensor | float) -> DistributedVector:
    return DistributedVector(
        (value.gx * scale).contiguous(),
        tuple((core * scale).contiguous() for core in value.global_cores),
    )


def vector_inner(left: DistributedVector, right: DistributedVector, mesh: ProcessMesh) -> torch.Tensor:
    return distributed_inner(
        left.gx, right.gx, left.global_cores, right.global_cores, mesh
    )


def vector_norm(value: DistributedVector, mesh: ProcessMesh) -> torch.Tensor:
    return distributed_norm(value.gx, value.global_cores, mesh)


def vector_zeros_like(value: DistributedVector) -> DistributedVector:
    return DistributedVector(
        torch.zeros_like(value.gx),
        tuple(torch.zeros_like(core) for core in value.global_cores),
    )


@dataclass(frozen=True)
class DistributedGMRESResult:
    solution: DistributedVector
    residual_norm: float
    iterations: int
    converged: bool


def distributed_gmres(
    action: Callable[[DistributedVector], DistributedVector],
    rhs: DistributedVector,
    mesh: ProcessMesh,
    *,
    tolerance: float = 1.0e-7,
    restart: int = 20,
    max_iterations: int = 80,
) -> DistributedGMRESResult:
    """Restarted Arnoldi with only its small Hessenberg matrix stored densely."""
    solution = vector_zeros_like(rhs)
    iterations = 0
    residual_value = float("inf")
    converged = False
    while iterations < max_iterations and not converged:
        residual = vector_add_scaled(rhs, action(solution), -1.0)
        beta = vector_norm(residual, mesh)
        residual_value = float(beta.item())
        if residual_value <= tolerance:
            converged = True
            break
        basis = [vector_scale(residual, 1.0 / beta)]
        columns = min(restart, max_iterations - iterations)
        hessenberg = torch.zeros(
            (columns + 1, columns), device=rhs.gx.device, dtype=torch.float32
        )
        used = 0
        for column in range(columns):
            work = action(basis[column])
            for row in range(column + 1):
                hessenberg[row, column] = vector_inner(basis[row], work, mesh)
                work = vector_add_scaled(work, basis[row], -hessenberg[row, column])
            hessenberg[column + 1, column] = vector_norm(work, mesh)
            used = column + 1
            if column + 1 < columns:
                denominator = hessenberg[column + 1, column]
                if float(denominator.item()) > torch.finfo(torch.float32).eps:
                    basis.append(vector_scale(work, 1.0 / denominator))
                else:
                    break
        target = torch.zeros(used + 1, device=rhs.gx.device)
        target[0] = beta
        coefficients = torch.linalg.lstsq(
            hessenberg[: used + 1, :used], target
        ).solution
        for index in range(used):
            solution = vector_add_scaled(solution, basis[index], coefficients[index])
        iterations += used
        residual_value = float(
            vector_norm(vector_add_scaled(rhs, action(solution), -1.0), mesh).item()
        )
        converged = residual_value <= tolerance
    return DistributedGMRESResult(solution, residual_value, iterations, converged)


@dataclass(frozen=True)
class DistributedNewtonResult:
    state: DistributedVector
    residual_norm: float
    iterations: int
    converged: bool
    line_search_level: int


def _global_bool(value: bool, device: torch.device, mesh: ProcessMesh) -> bool:
    flag = torch.tensor(1 if value else 0, device=device, dtype=torch.int32)
    if dist.is_initialized() and mesh.world_size > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def distributed_newton(
    initial: DistributedVector,
    residual: Callable[[DistributedVector], DistributedVector],
    jacobian: Callable[[DistributedVector, DistributedVector], DistributedVector],
    energy: Callable[[DistributedVector], torch.Tensor],
    mesh: ProcessMesh,
    *,
    reference_energy: torch.Tensor,
    tolerance: float = 1.0e-6,
    max_iterations: int = 10,
    line_search_levels: int = 8,
) -> DistributedNewtonResult:
    state = initial
    last_level = 0
    for iteration in range(max_iterations):
        value = residual(state)
        current_norm = float(vector_norm(value, mesh).item())
        if _global_bool(current_norm <= tolerance, state.gx.device, mesh):
            return DistributedNewtonResult(state, current_norm, iteration, True, last_level)
        linear = distributed_gmres(
            lambda direction: jacobian(state, direction),
            vector_scale(value, -1.0),
            mesh,
        )
        accepted = False
        for level in range(line_search_levels + 1):
            candidate = vector_add_scaled(state, linear.solution, 2.0 ** (-level))
            candidate_norm = float(vector_norm(residual(candidate), mesh).item())
            candidate_energy = energy(candidate)
            local_accept = (
                candidate_norm < current_norm
                and float(candidate_energy.item()) <= float(reference_energy.item()) + 1.0e-6
                and bool(torch.isfinite(candidate_energy).item())
            )
            if _global_bool(local_accept, state.gx.device, mesh):
                state = candidate
                last_level = level
                accepted = True
                break
        if not accepted:
            return DistributedNewtonResult(state, current_norm, iteration + 1, False, last_level)
    final_norm = float(vector_norm(residual(state), mesh).item())
    return DistributedNewtonResult(state, final_norm, max_iterations, final_norm <= tolerance, last_level)
