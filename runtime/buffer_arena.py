"""Aligned reusable tensor arena with category and lifetime checks."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BufferRequest:
    name: str
    category: str
    size_bytes: int
    start_phase: int
    end_phase: int
    alignment: int = 256

    def validate(self) -> None:
        if not self.name or not self.category:
            raise ValueError("buffer request names must be nonempty")
        if self.size_bytes <= 0 or self.alignment <= 0:
            raise ValueError("buffer size and alignment must be positive")
        if self.start_phase < 0 or self.end_phase < self.start_phase:
            raise ValueError("buffer lifetime is invalid")


@dataclass(frozen=True)
class BufferHandle:
    request: BufferRequest
    offset: int

    @property
    def end_offset(self) -> int:
        return self.offset + self.request.size_bytes


def _lifetimes_overlap(left: BufferRequest, right: BufferRequest) -> bool:
    return not (
        left.end_phase < right.start_phase
        or right.end_phase < left.start_phase
    )


class BufferArena:
    def __init__(
        self,
        requests: list[BufferRequest],
        *,
        device: torch.device | str,
        category_limits: dict[str, int],
    ) -> None:
        if not requests:
            raise ValueError("buffer arena requires at least one request")
        for request in requests:
            request.validate()
            if request.category not in category_limits:
                raise KeyError(f"missing category limit: {request.category}")
        self.device = torch.device(device)
        self.category_limits = dict(category_limits)
        self.handles: dict[str, BufferHandle] = {}
        placed: list[BufferHandle] = []
        category_peaks: dict[str, int] = {}
        for request in sorted(
            requests,
            key=lambda value: (
                value.start_phase,
                -value.size_bytes,
                value.name,
            ),
        ):
            offset = 0
            while True:
                offset = (
                    (offset + request.alignment - 1)
                    // request.alignment
                    * request.alignment
                )
                conflict = next(
                    (
                        handle
                        for handle in placed
                        if _lifetimes_overlap(request, handle.request)
                        and not (
                            offset + request.size_bytes <= handle.offset
                            or handle.end_offset <= offset
                        )
                    ),
                    None,
                )
                if conflict is None:
                    break
                offset = conflict.end_offset
            handle = BufferHandle(request, offset)
            placed.append(handle)
            self.handles[request.name] = handle
            category_peaks[request.category] = max(
                category_peaks.get(request.category, 0),
                request.size_bytes,
            )
        for category, peak in category_peaks.items():
            if peak > category_limits[category]:
                raise MemoryError(
                    f"{category} arena peak {peak} exceeds {category_limits[category]}"
                )
        self.total_bytes = max(handle.end_offset for handle in placed)
        self.storage = torch.empty(
            self.total_bytes,
            dtype=torch.uint8,
            device=self.device,
        )

    def bytes_view(self, name: str) -> torch.Tensor:
        handle = self.handles[name]
        return self.storage.narrow(
            0, handle.offset, handle.request.size_bytes
        )

    def report(self) -> dict[str, object]:
        return {
            "total_bytes": self.total_bytes,
            "device": str(self.device),
            "buffers": {
                name: {
                    "category": handle.request.category,
                    "offset": handle.offset,
                    "size_bytes": handle.request.size_bytes,
                    "start_phase": handle.request.start_phase,
                    "end_phase": handle.request.end_phase,
                }
                for name, handle in sorted(self.handles.items())
            },
        }
