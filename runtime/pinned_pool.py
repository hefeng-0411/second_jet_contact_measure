"""Bounded preallocated pinned-host tensor pools."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading
import time
from typing import Iterator

import torch


@dataclass(frozen=True)
class PinnedLease:
    slot: int
    tensor: torch.Tensor


class PinnedTensorPool:
    def __init__(
        self,
        capacity: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        memory_format: torch.memory_format = torch.contiguous_format,
    ) -> None:
        if capacity <= 0 or not shape or min(shape) <= 0:
            raise ValueError("pinned pool capacity and shape must be positive")
        self.capacity = capacity
        self.shape = shape
        self.dtype = dtype
        self.memory_format = memory_format
        use_pin = torch.cuda.is_available()
        self._tensors = [
            torch.empty(
                shape,
                dtype=dtype,
                pin_memory=use_pin,
                memory_format=memory_format,
            )
            for _ in range(capacity)
        ]
        self._available = list(range(capacity))
        self._leased: set[int] = set()
        self._condition = threading.Condition()
        self.peak_leases = 0

    def acquire(self, timeout_seconds: float | None = None) -> PinnedLease:
        if timeout_seconds is not None and timeout_seconds < 0:
            raise ValueError("pool timeout must be nonnegative")
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + timeout_seconds
        )
        with self._condition:
            while not self._available:
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("pinned tensor pool acquisition timed out")
                self._condition.wait(remaining)
            slot = self._available.pop(0)
            self._leased.add(slot)
            self.peak_leases = max(self.peak_leases, len(self._leased))
            return PinnedLease(slot, self._tensors[slot])

    def release(self, lease: PinnedLease) -> None:
        with self._condition:
            if (
                lease.slot not in self._leased
                or self._tensors[lease.slot] is not lease.tensor
            ):
                raise ValueError("pinned pool lease is invalid or already released")
            self._leased.remove(lease.slot)
            self._available.append(lease.slot)
            self._available.sort()
            self._condition.notify()

    @contextmanager
    def leased(
        self, timeout_seconds: float | None = None
    ) -> Iterator[PinnedLease]:
        lease = self.acquire(timeout_seconds)
        try:
            yield lease
        finally:
            self.release(lease)

    def report(self) -> dict[str, int]:
        element_size = torch.empty((), dtype=self.dtype).element_size()
        elements = 1
        for value in self.shape:
            elements *= value
        return {
            "capacity": self.capacity,
            "bytes": self.capacity * elements * element_size,
            "active_leases": len(self._leased),
            "peak_leases": self.peak_leases,
        }
