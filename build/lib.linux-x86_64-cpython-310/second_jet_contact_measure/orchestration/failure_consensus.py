"""Collective failure agreement for critical Protocol 5 stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class FailureRecord:
    stage: str
    rank: int
    uid: str
    tensor: str
    shape: list[int]
    dtype: str
    minimum: float
    maximum: float
    finite_count: int
    contract_hash: str
    solver_status: str
    exception: str

    def to_dict(self) -> dict:
        return asdict(self)


def tensor_failure_record(
    stage: str,
    rank: int,
    uid: str,
    name: str,
    tensor: torch.Tensor,
    contract_hash: str,
    solver_status: str,
    exception: str = "",
) -> FailureRecord:
    finite = torch.isfinite(tensor)
    finite_values = tensor[finite].float()
    minimum = float(finite_values.min()) if finite_values.numel() else float("nan")
    maximum = float(finite_values.max()) if finite_values.numel() else float("nan")
    return FailureRecord(
        stage,
        rank,
        uid,
        name,
        list(tensor.shape),
        str(tensor.dtype),
        minimum,
        maximum,
        int(finite.sum()),
        contract_hash,
        solver_status,
        exception,
    )


def global_validity(local_valid: bool, device: torch.device | str) -> bool:
    value = torch.tensor(int(local_valid), dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
    return bool(value.item())
