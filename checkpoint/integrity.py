"""SHA-256 and exact tensor metadata validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .schema import TensorRecord


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes(order="C")).hexdigest()


def verify_file(path: Path, expected_hash: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint file is missing: {path}")
    observed = file_sha256(path)
    if observed != expected_hash:
        raise RuntimeError(
            f"checkpoint hash mismatch path={path} observed={observed} expected={expected_hash}"
        )


def verify_tensor(tensor: torch.Tensor, record: TensorRecord) -> None:
    if list(tensor.shape) != record.physical_shape:
        raise ValueError(f"tensor shape mismatch for {record.tensor_name}")
    if str(tensor.dtype) != record.dtype:
        raise TypeError(f"tensor dtype mismatch for {record.tensor_name}")
    if list(tensor.stride()) != record.stride:
        raise ValueError(f"tensor stride mismatch for {record.tensor_name}")
    if tensor_sha256(tensor) != record.tensor_hash:
        raise RuntimeError(f"tensor byte mismatch for {record.tensor_name}")
