"""Evaluation-only execution; evaluation views never update reconstruction state."""

from __future__ import annotations

import torch

from .distributed_engine import DistributedEngine


def evaluate(engine: DistributedEngine) -> dict[str, float]:
    local_views = engine.views.count
    value = torch.tensor(float(local_views), device="cuda")
    return {"local_conditioning_views": float(value.item()), "state_updates": 0.0}
