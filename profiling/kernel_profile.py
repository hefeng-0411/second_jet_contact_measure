"""Torch-profiler kernel ranking with repeated CUDA-event measurements."""

from __future__ import annotations

from dataclasses import dataclass
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from .nvtx import annotated_range


@dataclass(frozen=True)
class RegionMeasurement:
    name: str
    samples_ms: tuple[float, ...]
    mean_ms: float
    standard_deviation_ms: float


def measure_region(
    name: str,
    operation: Callable[[], object],
    *,
    repeats: int = 5,
    warmup: int = 2,
    device: torch.device | str = "cuda",
) -> RegionMeasurement:
    if repeats < 1 or warmup < 0:
        raise ValueError("profiling repetitions are invalid")
    device_value = torch.device(device)
    for _ in range(warmup):
        operation()
    if device_value.type == "cuda":
        torch.cuda.synchronize(device_value)
    values: list[float] = []
    for _ in range(repeats):
        if device_value.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with annotated_range(name):
                operation()
            end.record()
            end.synchronize()
            values.append(float(start.elapsed_time(end)))
        else:
            start_time = time.perf_counter_ns()
            with annotated_range(name):
                operation()
            values.append((time.perf_counter_ns() - start_time) / 1.0e6)
    return RegionMeasurement(
        name,
        tuple(values),
        statistics.fmean(values),
        statistics.pstdev(values),
    )


def torch_profile_regions(
    regions: dict[str, Callable[[], object]],
    *,
    trace_path: str | Path,
    with_stack: bool = False,
) -> dict[str, object]:
    if not regions:
        raise ValueError("at least one profile region is required")
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=with_stack,
    ) as profile:
        for name, operation in regions.items():
            with annotated_range(name):
                operation()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    trace = Path(trace_path)
    trace.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(trace))
    events = []
    for item in profile.key_averages():
        cuda_total = float(
            getattr(item, "device_time_total", getattr(item, "cuda_time_total", 0.0))
        )
        events.append(
            {
                "name": item.key,
                "calls": int(item.count),
                "cpu_total_us": float(item.cpu_time_total),
                "cuda_total_us": cuda_total,
                "self_cpu_memory_bytes": int(item.self_cpu_memory_usage),
                "self_cuda_memory_bytes": int(
                    getattr(
                        item,
                        "self_device_memory_usage",
                        getattr(item, "self_cuda_memory_usage", 0),
                    )
                ),
            }
        )
    events.sort(
        key=lambda value: (
            -value["cuda_total_us"],
            -value["cpu_total_us"],
            value["name"],
        )
    )
    return {
        "trace": str(trace),
        "event_count": len(events),
        "kernel_time_ranking": events[:50],
    }
