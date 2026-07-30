"""Collective memory-aware planning for user-selected CUDA devices."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ..config.protocol5 import Protocol5Config
from ..config.protocol5 import load_protocol5_config
from ..orchestration.lifecycle import atomic_write_json


@dataclass(frozen=True)
class ResourcePlan:
    enabled: bool
    visible_devices: str
    world_size: int
    minimum_free_bytes: int
    minimum_total_bytes: int
    target_fraction: float
    reserve_bytes: int
    usable_bytes: int
    training_batch_size: int
    evaluation_view_microbatch: int
    extraction_spatial_tile: int
    allow_tf32: bool
    numerical_policy: str

    def to_dict(self) -> dict:
        return asdict(self)


def _collective_minimum(value: int, device: torch.device) -> int:
    tensor = torch.tensor(value, dtype=torch.int64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return int(tensor.item())


def plan_resources(
    config: Protocol5Config,
    device: torch.device,
    *,
    free_bytes: int | None = None,
    total_bytes: int | None = None,
) -> tuple[Protocol5Config, ResourcePlan]:
    if free_bytes is None or total_bytes is None:
        observed_free, observed_total = torch.cuda.mem_get_info(device)
        free_bytes = int(observed_free)
        total_bytes = int(observed_total)
    minimum_free = _collective_minimum(free_bytes, device)
    minimum_total = _collective_minimum(total_bytes, device)
    reserve = int(config.memory_reserve_gib * (1024**3))
    usable = max(0, int(minimum_free * config.memory_target_fraction) - reserve)
    if config.auto_tune_memory:
        batch_size = min(
            config.max_batch_size,
            max(
                config.batch_size,
                usable // config.estimated_training_bytes_per_sample,
            ),
        )
        view_microbatch = min(
            config.max_view_microbatch,
            max(
                config.view_microbatch,
                usable // config.estimated_evaluation_bytes_per_view,
            ),
        )
        extraction_tile = min(
            config.max_extraction_spatial_tile,
            max(
                config.extraction_spatial_tile,
                usable // config.estimated_extraction_bytes_per_point,
            ),
        )
    else:
        batch_size = config.batch_size
        view_microbatch = config.view_microbatch
        extraction_tile = config.extraction_spatial_tile
    batch_size = max(1, int(batch_size))
    view_microbatch = max(1, int(view_microbatch))
    extraction_tile = max(1, int(extraction_tile))
    tuned = replace(
        config,
        batch_size=batch_size,
        view_microbatch=view_microbatch,
        extraction_spatial_tile=extraction_tile,
    )
    plan = ResourcePlan(
        config.auto_tune_memory,
        os.environ.get("CUDA_VISIBLE_DEVICES", "all visible CUDA devices"),
        config.world_size,
        minimum_free,
        minimum_total,
        config.memory_target_fraction,
        reserve,
        usable,
        batch_size,
        view_microbatch,
        extraction_tile,
        config.allow_tf32,
        (
            "FP32 masters/solver/metrics preserved; only independent batch, "
            "view-microbatch, and extraction-tile dimensions are scaled"
        ),
    )
    return tuned, plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    config = load_protocol5_config(args.config)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    if dist.get_world_size() != config.world_size:
        raise RuntimeError("resource-plan world size does not match the configuration")
    tuned, plan = plan_resources(config, torch.device(f"cuda:{local_rank}"))
    report = {
        "status": "passed",
        "resource_plan": plan.to_dict(),
        "effective_configuration": {
            "batch_size": tuned.batch_size,
            "view_microbatch": tuned.view_microbatch,
            "extraction_spatial_tile": tuned.extraction_spatial_tile,
        },
    }
    if dist.get_rank() == 0:
        if args.output is not None:
            atomic_write_json(Path(args.output), report)
        print(json.dumps(report, indent=2, sort_keys=True))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
