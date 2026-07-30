"""Collective two-phase optimizer commit."""

from __future__ import annotations

import torch
import torch.distributed as dist

from .adamw import AdamWProposal, DirectAdamW


def replicated_proposals_match(
    proposal: AdamWProposal,
    replicated_names: list[str] | tuple[str],
    *,
    tolerance: float = 1.0e-7,
) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return True
    valid = True
    world = dist.get_world_size()
    for name in replicated_names:
        value = proposal.parameters[name]
        mean = value.clone()
        dist.all_reduce(mean, op=dist.ReduceOp.SUM)
        mean.div_(world)
        valid = valid and bool(torch.max(torch.abs(value - mean)) <= tolerance)
    return valid


def commit_if_globally_valid(
    optimizer: DirectAdamW,
    proposal: AdamWProposal,
    *,
    local_valid: bool,
    device: torch.device | str,
) -> bool:
    value = torch.tensor(int(local_valid), dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
    globally_valid = bool(value.item())
    if globally_valid:
        optimizer.commit(proposal)
    return globally_valid
