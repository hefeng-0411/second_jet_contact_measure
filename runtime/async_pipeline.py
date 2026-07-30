"""Bounded deterministic disk-to-device prefetch ring."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import threading
import time
from typing import Callable, Generic, Iterable, Iterator, TypeVar

import torch


Source = TypeVar("Source")
ReadValue = TypeVar("ReadValue")
Decoded = TypeVar("Decoded")
Canonical = TypeVar("Canonical")
Pinned = TypeVar("Pinned")
DeviceValue = TypeVar("DeviceValue")


class SlotState(str, Enum):
    EMPTY = "EMPTY"
    READING = "READING"
    DECODING = "DECODING"
    PINNED_READY = "PINNED_READY"
    H2D_IN_FLIGHT = "H2D_IN_FLIGHT"
    DEVICE_READY = "DEVICE_READY"
    IN_USE = "IN_USE"
    RECYCLABLE = "RECYCLABLE"


@dataclass
class PipelineSlot(Generic[DeviceValue]):
    slot: int
    sequence: int | None = None
    state: SlotState = SlotState.EMPTY
    payload: DeviceValue | None = None
    event: torch.cuda.Event | None = None


@dataclass(frozen=True)
class PipelineMeasurement:
    item_count: int
    input_pipeline_seconds: float
    visible_input_stall_seconds: float
    overlap_ratio: float
    state_transitions: tuple[tuple[int, str], ...]


class DeterministicAsyncPipeline(
    Generic[Source, ReadValue, Decoded, Canonical, Pinned, DeviceValue]
):
    def __init__(
        self,
        *,
        prefetch_slots: int,
        io_workers: int,
        read: Callable[[Source], ReadValue],
        decode: Callable[[ReadValue], Decoded],
        canonicalize: Callable[[Decoded], Canonical],
        pin: Callable[[Canonical], Pinned],
        transfer: Callable[[Pinned, torch.device, torch.cuda.Stream | None], DeviceValue],
        device: torch.device | str,
    ) -> None:
        if prefetch_slots <= 0 or io_workers <= 0:
            raise ValueError("prefetch slots and I/O workers must be positive")
        self.prefetch_slots = prefetch_slots
        self.io_workers = io_workers
        self.read = read
        self.decode = decode
        self.canonicalize = canonicalize
        self.pin = pin
        self.transfer = transfer
        self.device = torch.device(device)
        self.slots = [PipelineSlot[DeviceValue](index) for index in range(prefetch_slots)]
        self.transfer_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        self._state_lock = threading.Lock()
        self._transitions: list[tuple[int, str]] = []
        self.last_measurement: PipelineMeasurement | None = None

    def _set_state(self, slot: PipelineSlot, state: SlotState) -> None:
        with self._state_lock:
            slot.state = state
            self._transitions.append((slot.slot, state.value))

    def _cpu_stages(self, slot: PipelineSlot, source: Source) -> Pinned:
        self._set_state(slot, SlotState.READING)
        raw = self.read(source)
        self._set_state(slot, SlotState.DECODING)
        decoded = self.decode(raw)
        canonical = self.canonicalize(decoded)
        pinned = self.pin(canonical)
        self._set_state(slot, SlotState.PINNED_READY)
        return pinned

    def map(self, sources: Iterable[Source]) -> Iterator[tuple[int, DeviceValue]]:
        source_values = iter(sources)
        futures: dict[int, tuple[PipelineSlot, Future[Pinned]]] = {}
        submitted = 0
        completed = 0
        start = time.perf_counter()
        visible_stall = 0.0
        self._transitions.clear()
        with ThreadPoolExecutor(
            max_workers=self.io_workers,
            thread_name_prefix="protocol6-io",
        ) as executor:
            exhausted = False
            while not exhausted and len(futures) < self.prefetch_slots:
                try:
                    source = next(source_values)
                except StopIteration:
                    exhausted = True
                    break
                slot = self.slots[submitted % self.prefetch_slots]
                if slot.state is not SlotState.EMPTY:
                    raise RuntimeError("prefetch slot was submitted before recycling")
                slot.sequence = submitted
                futures[submitted] = (
                    slot,
                    executor.submit(self._cpu_stages, slot, source),
                )
                submitted += 1
            while completed < submitted:
                slot, future = futures.pop(completed)
                wait_start = time.perf_counter()
                pinned = future.result()
                visible_stall += time.perf_counter() - wait_start
                self._set_state(slot, SlotState.H2D_IN_FLIGHT)
                if self.transfer_stream is not None:
                    with torch.cuda.stream(self.transfer_stream):
                        payload = self.transfer(
                            pinned, self.device, self.transfer_stream
                        )
                        event = torch.cuda.Event()
                        event.record(self.transfer_stream)
                    event.synchronize()
                    slot.event = event
                else:
                    payload = self.transfer(pinned, self.device, None)
                slot.payload = payload
                self._set_state(slot, SlotState.DEVICE_READY)
                self._set_state(slot, SlotState.IN_USE)
                yield completed, payload
                self._set_state(slot, SlotState.RECYCLABLE)
                slot.payload = None
                slot.event = None
                slot.sequence = None
                self._set_state(slot, SlotState.EMPTY)
                completed += 1
                if not exhausted:
                    try:
                        source = next(source_values)
                    except StopIteration:
                        exhausted = True
                    else:
                        slot.sequence = submitted
                        futures[submitted] = (
                            slot,
                            executor.submit(self._cpu_stages, slot, source),
                        )
                        submitted += 1
        elapsed = time.perf_counter() - start
        self.last_measurement = PipelineMeasurement(
            completed,
            elapsed,
            visible_stall,
            1.0 - min(visible_stall / max(elapsed, 1.0e-12), 1.0),
            tuple(self._transitions),
        )


def pread_all(path: str | Path, block_bytes: int = 4 * 1024 * 1024) -> bytes:
    if block_bytes <= 0:
        raise ValueError("pread block size must be positive")
    source = Path(path)
    descriptor = source.open("rb", buffering=0)
    try:
        chunks = []
        while True:
            block = descriptor.read(block_bytes)
            if not block:
                break
            chunks.append(block)
        return b"".join(chunks)
    finally:
        descriptor.close()
