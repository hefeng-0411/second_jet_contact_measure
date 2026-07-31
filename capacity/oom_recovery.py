"""Workload-only OOM fallback that preserves mathematical state."""

from __future__ import annotations

from dataclasses import replace
from copy import deepcopy

from .saturation_search import CapacityProfile


def reduce_after_oom(profile: CapacityProfile) -> CapacityProfile:
    if profile.contact_chunk > 256:
        return replace(profile, contact_chunk=max(256, profile.contact_chunk // 2))
    if profile.view_microbatch > 1:
        return replace(profile, view_microbatch=max(1, profile.view_microbatch // 2))
    if profile.gradient_accumulation < 64:
        return replace(profile, gradient_accumulation=profile.gradient_accumulation * 2)
    if profile.object_batch > 1:
        return replace(profile, object_batch=max(1, profile.object_batch // 2))
    if profile.prefetch_depth > 1:
        return replace(profile, prefetch_depth=profile.prefetch_depth - 1)
    raise RuntimeError("OOM recovery exhausted all runtime-capacity reductions")


def snapshot_numerical_state(parameters, optimizer, ema, scheduler, cursor: int) -> dict:
    return {
        "parameters": {name: value.detach().clone() for name, value in parameters.items()},
        "optimizer": deepcopy(optimizer.state_dict()),
        "ema": deepcopy(ema.state_dict()),
        "scheduler": deepcopy(scheduler.state_dict()),
        "cursor": int(cursor),
    }


def restore_numerical_state(snapshot: dict, parameters, optimizer, ema, scheduler) -> int:
    for name, target in parameters.items():
        source = snapshot["parameters"][name]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f"OOM rollback tensor schema mismatch for {name}")
        target.data.copy_(source)
    optimizer.load_state_dict(snapshot["optimizer"])
    ema.load_state_dict(snapshot["ema"], parameters)
    scheduler.load_state_dict(snapshot["scheduler"])
    return int(snapshot["cursor"])
