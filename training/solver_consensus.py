"""Global classification of rank-local implicit-solver outcomes."""

from __future__ import annotations

import math
from typing import TypeVar

import torch
import torch.distributed as dist

from ..errors import ImplicitSolverError


SolverResult = TypeVar("SolverResult")


def require_global_solver_success(
    result: SolverResult | None,
    error: BaseException | None,
    *,
    phase: str,
    device: torch.device | str,
) -> SolverResult:
    """Make every rank take the same OOM, retry, or success branch."""
    residual = float(getattr(result, "residual_norm", math.inf))
    converged = bool(getattr(result, "converged", False))
    if isinstance(error, torch.OutOfMemoryError):
        local_code = 2
    elif error is not None or result is None or not converged or not math.isfinite(residual):
        local_code = 1
    else:
        local_code = 0
    code = torch.tensor(local_code, dtype=torch.int32, device=device)
    worst_residual = torch.tensor(
        residual if math.isfinite(residual) else torch.finfo(torch.float64).max,
        dtype=torch.float64,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(code, op=dist.ReduceOp.MAX)
        dist.all_reduce(worst_residual, op=dist.ReduceOp.MAX)
    global_code = int(code.item())
    if global_code == 2:
        raise torch.OutOfMemoryError(f"implicit {phase} solve exhausted CUDA memory")
    if global_code == 1:
        raise ImplicitSolverError(phase, float(worst_residual))
    assert result is not None
    return result
