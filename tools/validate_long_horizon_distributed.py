"""Physical multi-GPU EMA, metric, and throughput parity gate."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ..ema.state import EMAState
from ..evaluation.metric_accumulator import MetricAccumulator
from ..evaluation.metric_reduction import reduce_accumulator
from ..orchestration.lifecycle import atomic_write_json
from ..scheduling.scheduler import LongHorizonScheduler
from ..training.adamw import AdamWConfig, DirectAdamW
from ..training.parameter_partition import OwnedParameter, OwnershipClass, ParameterPartition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.steps < 10:
        raise ValueError("distributed endurance requires at least ten steps")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", init_method="env://")
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    parameter = torch.linspace(-0.2, 0.3, 4096, device=device).requires_grad_(True)
    partition = ParameterPartition.classify(
        [OwnedParameter("weight", parameter, OwnershipClass.REPLICATED_GLOBAL)]
    )
    optimizer = DirectAdamW(
        partition,
        AdamWConfig(learning_rate=2.0e-3, weight_decay=1.0e-2),
    )
    scheduler = LongHorizonScheduler(2.0e-3, 1.0e-5, 10, 100, 2.0, 0.9, 0.5, 0.95)
    ema = EMAState({"weight": parameter}, maximum_decay=0.9999, power=0.75)
    gradient = torch.empty_like(parameter)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_after_warmup = 0
    dist.barrier()
    start = time.perf_counter()
    for step in range(args.steps):
        gradient.copy_(torch.sin(parameter.detach() + (step + 1) * 0.001 + rank * 1.0e-4))
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
        gradient.div_(dist.get_world_size())
        parameter.grad = gradient
        before = {"weight": parameter.detach().clone()}
        optimizer.commit(optimizer.propose(learning_rate=scheduler.rate()))
        after = {"weight": parameter.detach().clone()}
        scheduler.advance_after_commit(
            parameter_before=before,
            parameter_after=after,
            gradient_before={"weight": gradient},
            gradient_after={"weight": gradient},
        )
        ema.update({"weight": parameter}, committed=True)
        if step == 19:
            torch.cuda.synchronize(device)
            allocated_after_warmup = torch.cuda.memory_allocated(device)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    ema_reference = ema.shadow["weight"].clone()
    dist.broadcast(ema_reference, src=0)
    ema_relative = torch.linalg.vector_norm(ema.shadow["weight"] - ema_reference) / (
        1 + torch.linalg.vector_norm(ema_reference)
    )
    dist.all_reduce(ema_relative, op=dist.ReduceOp.MAX)

    accumulator = MetricAccumulator.allocate(device)
    sse = torch.tensor([rank + 1.0], dtype=torch.float64, device=device)
    pixels = torch.tensor([10.0 + rank], dtype=torch.float64, device=device)
    per_view = -10 * torch.log10(sse / pixels)
    accumulator.add_psnr(sse, pixels, per_view)
    accumulator.add_ssim(torch.tensor([0.80 + 0.01 * rank], device=device))
    accumulator.add_lpips(torch.tensor([0.20 - 0.01 * rank], device=device))
    metrics = reduce_accumulator(accumulator, distributed=True)
    world = dist.get_world_size()
    reference_sse = sum(index + 1.0 for index in range(world))
    reference_pixels = sum(10.0 + index for index in range(world))
    reference_psnr = -10 * math.log10(reference_sse / reference_pixels)
    metric_relative = abs(metrics["global_pixel_weighted_psnr"] - reference_psnr) / (
        1 + abs(reference_psnr)
    )
    elapsed_tensor = torch.tensor(elapsed, dtype=torch.float64, device=device)
    peak_tensor = torch.tensor(torch.cuda.max_memory_allocated(device), dtype=torch.int64, device=device)
    growth_tensor = torch.tensor(
        torch.cuda.memory_allocated(device) - allocated_after_warmup,
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(growth_tensor, op=dist.ReduceOp.MAX)
    report = {
        "world_size": world,
        "device": torch.cuda.get_device_name(device),
        "committed_steps": args.steps,
        "elapsed_seconds_max_rank": float(elapsed_tensor),
        "committed_steps_per_second": args.steps / float(elapsed_tensor),
        "peak_cuda_bytes_max_rank": int(peak_tensor),
        "allocated_growth_after_warmup_bytes_max_rank": int(growth_tensor),
        "ema_replica_relative_error": float(ema_relative),
        "distributed_metric_relative_error": metric_relative,
        "metrics": metrics,
        "status": (
            "passed"
            if float(ema_relative) < 1.0e-6
            and metric_relative < 1.0e-6
            and int(growth_tensor) < 1024 * 1024
            else "failed"
        ),
    }
    if rank == 0:
        atomic_write_json(Path(args.output), report)
        print(report)
    dist.barrier()
    dist.destroy_process_group()
    if report["status"] != "passed":
        raise RuntimeError("distributed long-horizon parity failed")


if __name__ == "__main__":
    main()
