"""Direct Protocol 5 optimizer-step coordinator."""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from ..profiling.nvtx import profile_range
from .adamw import DirectAdamW
from .gradient_norm import clip_gradients, global_gradient_norm
from .gradient_sync import synchronize_gradients
from .parameter_partition import ParameterPartition
from .step_commit import commit_if_globally_valid, replicated_proposals_match


@dataclass(frozen=True)
class StepResult:
    committed: bool
    optimizer_step: int
    gradient_norm: float
    clipping_factor: float
    gradient_synchronization_seconds: float
    optimizer_seconds: float


@profile_range("P5 optimizer")
def optimizer_step(
    optimizer: DirectAdamW,
    partition: ParameterPartition,
    *,
    world_rank: int,
    g_v: int,
    view_group: object | None,
    threshold: float,
    device: torch.device | str,
    learning_rate: float | dict[str, float],
) -> StepResult:
    synchronization_start = time.perf_counter()
    synchronize_gradients(partition, view_group=view_group)
    norm = global_gradient_norm(partition, world_rank=world_rank, g_v=g_v)
    factor = clip_gradients(partition, norm, threshold=threshold)
    gradient_synchronization_seconds = time.perf_counter() - synchronization_start
    optimizer_start = time.perf_counter()
    proposal = optimizer.propose(learning_rate=learning_rate)
    names = [item.name for item in partition.replicated]
    local_valid = proposal.finite() and replicated_proposals_match(
        proposal,
        names,
    )
    committed = commit_if_globally_valid(
        optimizer,
        proposal,
        local_valid=local_valid,
        device=device,
    )
    optimizer_seconds = time.perf_counter() - optimizer_start
    return StepResult(
        committed,
        optimizer.step_number,
        float(norm),
        float(factor),
        gradient_synchronization_seconds,
        optimizer_seconds,
    )
