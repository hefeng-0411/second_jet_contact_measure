"""Bounded nonblocking validation queue over immutable checkpoint paths."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Callable


@dataclass(frozen=True)
class ValidationRequest:
    generation: int
    step: int
    checkpoint: Path


class ValidationQueue:
    def __init__(self, worker: Callable[[ValidationRequest], dict], *, max_pending: int = 2) -> None:
        if max_pending not in (1, 2):
            raise ValueError("validation queue capacity must be one or two")
        self.worker = worker
        self.max_pending = max_pending
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="validation")
        self._lock = threading.Lock()
        self._running: tuple[ValidationRequest, Future] | None = None
        self._pending: ValidationRequest | None = None

    def submit(self, request: ValidationRequest) -> None:
        with self._lock:
            if self._running is None:
                self._running = (request, self.executor.submit(self.worker, request))
            elif self.max_pending == 1:
                self._pending = request
            else:
                self._pending = request

    def poll(self) -> list[dict]:
        completed: list[dict] = []
        with self._lock:
            if self._running is not None and self._running[1].done():
                request, future = self._running
                result = future.result()
                result.setdefault("generation", request.generation)
                result.setdefault("global_step", request.step)
                completed.append(result)
                self._running = None
                if self._pending is not None:
                    pending = self._pending
                    self._pending = None
                    self._running = (pending, self.executor.submit(self.worker, pending))
        return completed

    def snapshot_requests(self) -> list[dict]:
        """Capture immutable work descriptors for exact restart during validation."""
        with self._lock:
            requests = []
            if self._running is not None:
                requests.append(self._running[0])
            if self._pending is not None:
                requests.append(self._pending)
        return [
            {
                "generation": request.generation,
                "step": request.step,
                "checkpoint": str(request.checkpoint.resolve()),
            }
            for request in requests
        ]

    def drain(self) -> list[dict]:
        results: list[dict] = []
        while True:
            with self._lock:
                running = self._running
                pending = self._pending
            if running is None and pending is None:
                break
            if running is not None:
                running[1].result()
            results.extend(self.poll())
        return results

    def close(self) -> None:
        self.drain()
        self.executor.shutdown(wait=True, cancel_futures=False)
