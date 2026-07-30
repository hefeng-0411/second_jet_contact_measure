"""Deterministic conditioning-view decomposition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ViewPartition:
    view_count: int
    view_size: int
    view_rank: int

    @property
    def bounds(self) -> tuple[int, int]:
        return (
            self.view_rank * self.view_count // self.view_size,
            (self.view_rank + 1) * self.view_count // self.view_size,
        )

    @property
    def indices(self) -> range:
        return range(*self.bounds)

    @property
    def count(self) -> int:
        start, stop = self.bounds
        return stop - start

    def validate(self) -> None:
        if self.view_count < 0 or self.view_size <= 0:
            raise ValueError("invalid view decomposition")
        if not 0 <= self.view_rank < self.view_size:
            raise ValueError("view rank is out of range")
