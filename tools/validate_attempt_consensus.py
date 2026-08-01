"""Physical multi-GPU validation for long-horizon attempt consensus."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from ..errors import ImplicitSolverError
from ..long_horizon.attempt_consensus import StepFailureKind, agree_step_attempt
from ..orchestration.lifecycle import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend, init_method="env://")
    rank = dist.get_rank()

    numerical_error = (
        ImplicitSolverError("adjoint", 1.5e-6) if rank == 3 else None
    )
    numerical = agree_step_attempt(numerical_error, device=device)
    if numerical.kind is not StepFailureKind.NUMERICAL:
        raise RuntimeError("numerical consensus classification failed")
    if [item.rank for item in numerical.failures] != [3]:
        raise RuntimeError("numerical consensus lost the originating rank")

    mixed_error: BaseException | None = None
    if rank == 2:
        mixed_error = torch.OutOfMemoryError("injected CUDA out of memory")
    elif rank == 3:
        mixed_error = FloatingPointError("injected nonfinite gradient")
    mixed = agree_step_attempt(mixed_error, device=device)
    if mixed.kind is not StepFailureKind.OUT_OF_MEMORY:
        raise RuntimeError("OOM consensus precedence failed")

    fatal_error = RuntimeError("injected NCCL communicator failure") if rank == 1 else None
    fatal = agree_step_attempt(fatal_error, device=device)
    if fatal.kind is not StepFailureKind.FATAL:
        raise RuntimeError("fatal consensus classification failed")
    if "rank 1 RuntimeError" not in fatal.message:
        raise RuntimeError("fatal consensus lost the remote diagnostic")

    report = {
        "world_size": dist.get_world_size(),
        "backend": args.backend,
        "device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "numerical": {
            "kind": numerical.kind.name,
            "failures": [item.to_dict() for item in numerical.failures],
        },
        "mixed": {
            "kind": mixed.kind.name,
            "failures": [item.to_dict() for item in mixed.failures],
        },
        "fatal": {
            "kind": fatal.kind.name,
            "failures": [item.to_dict() for item in fatal.failures],
            "message": fatal.message,
        },
        "status": "passed",
    }
    if rank == 0:
        atomic_write_json(Path(args.output), report)
        print(report)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
