"""Analytical topology and communication accounting."""

from __future__ import annotations

from dataclasses import dataclass


def halo_volume(local_shape_zyx: tuple[int, int, int], width: int = 2) -> int:
    n3, n2, n1 = local_shape_zyx
    return (
        2 * width * (n1 * n2 + n1 * n3 + n2 * n3)
        + 4 * width * width * (n1 + n2 + n3)
        + 8 * width**3
    )


@dataclass(frozen=True)
class CommunicationAccounting:
    halo_bytes: int
    route_bytes: int
    view_reduction_bytes: int
    global_core_bytes: int

    @property
    def total_bytes(self) -> int:
        return (
            self.halo_bytes
            + self.route_bytes
            + self.view_reduction_bytes
            + self.global_core_bytes
        )
