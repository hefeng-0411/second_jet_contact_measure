"""Deterministic numeric training batch descriptors."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch


@dataclass(frozen=True)
class BatchDescriptor:
    epoch: int
    global_step: int
    uids: tuple[str]
    conditioning_view_indices: torch.Tensor
    dataset_schema_hash: str
    contract_hashes: dict[str, str]
    global_seed: int

    def validate(self) -> None:
        if self.epoch < 0 or self.global_step < 0:
            raise ValueError("batch counters must be nonnegative")
        if not self.uids:
            raise ValueError("a batch descriptor requires at least one UID")
        if self.conditioning_view_indices.shape != (len(self.uids), 24):
            raise ValueError("conditioning view indices must have shape [B,24]")
        if self.conditioning_view_indices.dtype != torch.int64:
            raise TypeError("conditioning view indices must be INT64")
        if torch.any(self.conditioning_view_indices < 0):
            raise ValueError("conditioning view indices must be nonnegative")
        if len(self.dataset_schema_hash) != 64:
            raise ValueError("dataset schema hash must be SHA-256")

    def numeric_uid_hashes(self, device: torch.device | str = "cpu") -> torch.Tensor:
        values = [
            int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], "little") & ((1 << 63) - 1)
            for uid in self.uids
        ]
        return torch.tensor(values, dtype=torch.int64, device=device)


def deterministic_batch_manifest(
    uids: list[str] | tuple[str],
    *,
    epochs: int,
    batch_size: int,
    global_seed: int,
    dataset_schema_hash: str,
    contract_hashes: dict[str, str],
) -> tuple[BatchDescriptor]:
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    ordered = tuple(sorted(uids))
    if not ordered:
        raise ValueError("UID manifest is empty")
    result: list[BatchDescriptor] = []
    step = 0
    for epoch in range(epochs):
        generator = torch.Generator(device="cpu").manual_seed(global_seed + epoch)
        permutation = torch.randperm(len(ordered), generator=generator).tolist()
        epoch_uids = [ordered[index] for index in permutation]
        for start in range(0, len(epoch_uids), batch_size):
            selected = tuple(epoch_uids[start : start + batch_size])
            views = torch.arange(24, dtype=torch.int64)[None].expand(
                len(selected), 24
            ).contiguous()
            descriptor = BatchDescriptor(
                epoch,
                step,
                selected,
                views,
                dataset_schema_hash,
                dict(sorted(contract_hashes.items())),
                global_seed,
            )
            descriptor.validate()
            result.append(descriptor)
            step += 1
    return tuple(result)
