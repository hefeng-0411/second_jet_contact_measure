"""Deterministic static-capacity shape buckets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class ShapeBucket:
    rays: int
    quadrature: int
    active_points: int

    def __post_init__(self) -> None:
        if min(self.rays, self.quadrature, self.active_points) <= 0:
            raise ValueError("shape-bucket capacities must be positive")

    def contains(self, shape: tuple[int, int, int]) -> bool:
        return all(
            value <= capacity
            for value, capacity in zip(
                shape, (self.rays, self.quadrature, self.active_points)
            )
        )

    @property
    def volume(self) -> int:
        return self.rays * self.quadrature * self.active_points


class ShapeBucketRegistry:
    def __init__(self, buckets: list[ShapeBucket]) -> None:
        if not buckets:
            raise ValueError("shape-bucket registry cannot be empty")
        self.buckets = tuple(
            sorted(set(buckets), key=lambda value: (value.volume, value))
        )

    def select(self, shape: tuple[int, int, int]) -> ShapeBucket:
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError("requested shape must contain three positive values")
        for bucket in self.buckets:
            if bucket.contains(shape):
                return bucket
        raise ValueError(f"no static bucket contains shape {shape}")
