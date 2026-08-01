"""Rank-consistent classification of complete training-step outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import math

import torch
import torch.distributed as dist

from ..errors import ImplicitSolverError


class StepFailureKind(IntEnum):
    """Collective priority for failures observed during one step attempt."""

    SUCCESS = 0
    NUMERICAL = 1
    OUT_OF_MEMORY = 2
    FATAL = 3


@dataclass(frozen=True)
class StepFailureRecord:
    kind: int
    rank: int
    exception_type: str
    message: str
    phase: str = ""
    residual: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StepAttemptConsensus:
    kind: StepFailureKind
    failures: tuple[StepFailureRecord, ...]

    @property
    def message(self) -> str:
        if not self.failures:
            return "training step succeeded"
        details = "; ".join(
            f"rank {item.rank} {item.exception_type}: {item.message}"
            for item in self.failures
        )
        return f"distributed training attempt failed ({self.kind.name.lower()}): {details}"


_OOM_MARKERS = (
    "out of memory",
    "cuda error: memory allocation",
    "cublas_status_alloc_failed",
    "cusparse_status_alloc_failed",
)

_NUMERICAL_MARKERS = (
    "nonfinite",
    "non-finite",
    "not finite",
    "converg",
    "residual",
    "singular",
    "numerical",
    "gradient",
    "optimizer commit consensus",
    "does not require grad",
)


def classify_step_exception(
    error: BaseException | None,
    *,
    rank: int,
) -> StepFailureRecord:
    """Classify only failures safe to retry; unknown runtime errors stay fatal."""
    if error is None:
        return StepFailureRecord(int(StepFailureKind.SUCCESS), rank, "", "")
    message = str(error)
    normalized = message.lower()
    if isinstance(error, torch.OutOfMemoryError) or any(
        marker in normalized for marker in _OOM_MARKERS
    ):
        kind = StepFailureKind.OUT_OF_MEMORY
    elif isinstance(error, (ImplicitSolverError, FloatingPointError)) or any(
        marker in normalized for marker in _NUMERICAL_MARKERS
    ):
        kind = StepFailureKind.NUMERICAL
    else:
        kind = StepFailureKind.FATAL
    residual = getattr(error, "residual", None)
    residual_value = None if residual is None else float(residual)
    if residual_value is not None and not math.isfinite(residual_value):
        residual_value = None
    return StepFailureRecord(
        int(kind),
        rank,
        type(error).__name__,
        message[:2048],
        str(getattr(error, "phase", "")),
        residual_value,
    )


def agree_step_attempt(
    error: BaseException | None,
    *,
    device: torch.device | str,
    rank: int | None = None,
) -> StepAttemptConsensus:
    """Return one failure decision and the originating diagnostics on every rank."""
    distributed = dist.is_available() and dist.is_initialized()
    world_rank = dist.get_rank() if distributed else (0 if rank is None else rank)
    local = classify_step_exception(error, rank=world_rank)
    code = torch.tensor(local.kind, dtype=torch.int32, device=device)
    if distributed:
        dist.all_reduce(code, op=dist.ReduceOp.MAX)
    kind = StepFailureKind(int(code.item()))
    if kind is StepFailureKind.SUCCESS:
        return StepAttemptConsensus(kind, ())
    if distributed:
        gathered: list[dict | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local.to_dict())
        failures = tuple(
            StepFailureRecord(**item)
            for item in gathered
            if item is not None and int(item["kind"]) != int(StepFailureKind.SUCCESS)
        )
    else:
        failures = (local,)
    return StepAttemptConsensus(kind, failures)
