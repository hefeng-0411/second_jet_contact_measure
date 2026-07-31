"""Typed Protocol 5 orchestration configuration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Protocol5Config:
    world_size: int
    spatial_size: int
    view_size: int
    device_family: str
    lattice_shape: tuple[int, int, int] = (8, 8, 8)
    batch_size: int = 1
    epochs: int = 1
    implicit_steps: int = 1
    time_step: float = 0.02
    minimum_time_step: float = 1.0e-4
    maximum_time_step: float = 0.02
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-2
    gradient_clip: float = 1.0
    checkpoint_interval: int = 1
    evaluation_interval: int = 1
    view_microbatch: int = 8
    allow_tf32: bool = False
    permit_partial_metrics: bool = False
    checkpoint_root: str = "checkpoints"
    output_root: str = "outputs"
    evaluation_root: str = "evaluation"
    lpips_alexnet_parameters: str = "/mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    lpips_linear_parameters: str = "/mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth"
    active_mass_threshold: float = 1.0e-5
    contact_confidence_threshold: float = 0.05
    mesh_threshold: float = 12.5668
    auto_tune_memory: bool = True
    memory_target_fraction: float = 0.90
    memory_reserve_gib: float = 4.0
    max_batch_size: int = 64
    max_view_microbatch: int = 150
    extraction_spatial_tile: int = 64
    max_extraction_spatial_tile: int = 4096
    estimated_training_bytes_per_sample: int = 268435456
    estimated_evaluation_bytes_per_view: int = 67108864
    estimated_extraction_bytes_per_point: int = 1048576

    def validate(self) -> None:
        if self.world_size not in (1, 2, 3, 4):
            raise ValueError("Protocol 5 supports world sizes 1, 2, 3, and 4")
        if self.spatial_size * self.view_size != self.world_size:
            raise ValueError("spatial_size * view_size must equal world_size")
        if self.device_family not in {"a6000", "a100"}:
            raise ValueError("device family must be a6000 or a100")
        if len(self.lattice_shape) != 3 or min(self.lattice_shape) < 4:
            raise ValueError("lattice shape must contain three sizes of at least four")
        positive = (
            self.batch_size,
            self.epochs,
            self.implicit_steps,
            self.time_step,
            self.minimum_time_step,
            self.maximum_time_step,
            self.learning_rate,
            self.gradient_clip,
            self.checkpoint_interval,
            self.evaluation_interval,
            self.view_microbatch,
            self.max_batch_size,
            self.max_view_microbatch,
            self.extraction_spatial_tile,
            self.max_extraction_spatial_tile,
            self.estimated_training_bytes_per_sample,
            self.estimated_evaluation_bytes_per_view,
            self.estimated_extraction_bytes_per_point,
        )
        if min(positive) <= 0:
            raise ValueError("Protocol 5 positive configuration values must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight decay must be nonnegative")
        if not self.minimum_time_step <= self.time_step <= self.maximum_time_step:
            raise ValueError("initial timestep must lie inside its adaptive bounds")
        if not 0 < self.memory_target_fraction <= 1:
            raise ValueError("memory target fraction must lie in (0,1]")
        if self.memory_reserve_gib < 0:
            raise ValueError("memory reserve must be nonnegative")
        if self.max_batch_size < self.batch_size:
            raise ValueError("maximum batch size cannot be below the configured batch")
        if self.max_view_microbatch < self.view_microbatch:
            raise ValueError("maximum view microbatch cannot be below its configured value")
        if self.max_extraction_spatial_tile < self.extraction_spatial_tile:
            raise ValueError("maximum extraction tile cannot be below its configured value")
        if min(
            self.active_mass_threshold,
            self.contact_confidence_threshold,
            self.mesh_threshold,
        ) < 0:
            raise ValueError("extraction thresholds must be nonnegative")


def load_protocol5_config(path: str | Path) -> Protocol5Config:
    values = json.loads(Path(path).read_text())
    allowed = set(Protocol5Config.__dataclass_fields__)
    config = Protocol5Config(
        **{key: value for key, value in values.items() if key in allowed}
    )
    config.validate()
    return config
