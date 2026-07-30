"""Hardware profiles that alter deployment settings, never mathematics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareProfile:
    """Per-deployment capacity and launch settings."""

    name: str
    gpu_family: str
    gpu_count: int
    memory_budget_gib: int
    batch_size: int
    image_slab_size: int
    stream_count: int
    kernel_tile_size: int
    cuda_architectures: tuple[str, ...] = ("8.0", "8.6")


def _profile(name: str, family: str, count: int, memory: int) -> HardwareProfile:
    return HardwareProfile(
        name=name,
        gpu_family=family,
        gpu_count=count,
        memory_budget_gib=memory,
        batch_size=max(1, count),
        image_slab_size=8 if memory <= 48 else 16,
        stream_count=2,
        kernel_tile_size=256,
    )


PROFILES = {
    "a6000_single_debug": _profile("a6000_single_debug", "NVIDIA RTX A6000", 1, 48),
    "a6000_2gpu": _profile("a6000_2gpu", "NVIDIA RTX A6000", 2, 48),
    "a6000_3gpu": _profile("a6000_3gpu", "NVIDIA RTX A6000", 3, 48),
    "a6000_4gpu": _profile("a6000_4gpu", "NVIDIA RTX A6000", 4, 48),
    "a100_2gpu": _profile("a100_2gpu", "NVIDIA A100 80GB", 2, 80),
    "a100_3gpu": _profile("a100_3gpu", "NVIDIA A100 80GB", 3, 80),
    "a100_4gpu": _profile("a100_4gpu", "NVIDIA A100 80GB", 4, 80),
}
