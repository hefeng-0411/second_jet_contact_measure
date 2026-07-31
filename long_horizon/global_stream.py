"""Deterministic globally shared traversal of the complete UID manifold."""

from __future__ import annotations

import hashlib
import random

import torch

from ..orchestration.batch_state import BatchDescriptor


def hash64(seed: int, epoch: int) -> int:
    payload = f"{seed}:{epoch}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


class GlobalUIDStream:
    def __init__(
        self,
        uids: tuple[str, ...] | list[str],
        *,
        batch_size: int,
        global_seed: int,
        cursor: int = 0,
        batch_step: int = 0,
    ) -> None:
        self.uids = tuple(sorted(uids))
        if not self.uids:
            raise ValueError("UID manifold is empty")
        if batch_size <= 0 or cursor < 0:
            raise ValueError("stream batch size must be positive and cursor nonnegative")
        self.batch_size = int(batch_size)
        self.global_seed = int(global_seed)
        self.cursor = int(cursor)
        self.batch_step = int(batch_step)
        self._epoch_cache: dict[int, tuple[str, ...]] = {}

    def epoch_order(self, epoch: int) -> tuple[str, ...]:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        if epoch not in self._epoch_cache:
            values = list(self.uids)
            random.Random(hash64(self.global_seed, epoch)).shuffle(values)
            self._epoch_cache = {epoch: tuple(values)}
        return self._epoch_cache[epoch]

    def peek(self) -> BatchDescriptor:
        count = len(self.uids)
        epoch = self.cursor // count
        offset = self.cursor % count
        order = self.epoch_order(epoch)
        selected = order[offset : min(count, offset + self.batch_size)]
        views = torch.arange(24, dtype=torch.int64)[None].expand(
            len(selected), 24
        ).contiguous()
        schema_id = hashlib.sha256("\n".join(self.uids).encode("utf-8")).hexdigest()
        descriptor = BatchDescriptor(
            epoch,
            self.batch_step,
            selected,
            views,
            schema_id,
            self.global_seed,
        )
        descriptor.validate()
        return descriptor

    def commit(self, descriptor: BatchDescriptor) -> None:
        expected = self.peek()
        if descriptor.uids != expected.uids or descriptor.epoch != expected.epoch:
            raise RuntimeError("attempted to commit a descriptor different from the stream head")
        self.cursor += len(descriptor.uids)
        self.batch_step += 1

    def state_dict(self) -> dict[str, int]:
        return {
            "cursor": self.cursor,
            "batch_size": self.batch_size,
            "global_seed": self.global_seed,
            "batch_step": self.batch_step,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        if int(state["batch_size"]) != self.batch_size:
            raise ValueError("stream batch-size mismatch")
        if int(state["global_seed"]) != self.global_seed:
            raise ValueError("stream seed mismatch")
        cursor = int(state["cursor"])
        if cursor < 0:
            raise ValueError("stream cursor must be nonnegative")
        self.cursor = cursor
        self.batch_step = int(state.get("batch_step", 0))
