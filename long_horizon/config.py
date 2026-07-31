"""Typed configuration for finite and externally terminated training."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from ..config.protocol5 import Protocol5Config


@dataclass(frozen=True)
class LongHorizonConfig:
    mode: str
    max_steps: int
    world_size: int
    spatial_size: int
    view_size: int
    device_family: str
    run_id: str = "long_horizon"
    seed: int = 505
    lattice_shape: tuple[int, int, int] = (8, 8, 8)
    implicit_steps: int = 1
    time_step: float = 0.02
    minimum_time_step: float = 1.0e-4
    maximum_time_step: float = 0.02
    solver_retry_limit: int = 8
    learning_rate: float = 1.0e-3
    minimum_learning_rate: float = 1.0e-5
    weight_decay: float = 1.0e-2
    gradient_clip: float = 1.0
    warmup_steps: int = 1000
    cosine_cycle_steps: int = 10000
    cosine_restart_multiplier: float = 2.0
    cosine_peak_decay: float = 0.9
    lipschitz_factor: float = 0.5
    lipschitz_decay: float = 0.95
    ema_max_decay: float = 0.9999
    ema_power: float = 0.75
    ema_offset: float = 10.0
    checkpoint_interval: int = 1000
    validation_interval: int = 1000
    max_pending_validations: int = 2
    validation_mode: str = "shared_gpu_low_priority_validation"
    object_batch_min: int = 1
    object_batch_max: int = 64
    view_microbatch_min: int = 1
    view_microbatch_max: int = 150
    contact_chunk_min: int = 256
    contact_chunk_max: int = 65536
    prefetch_min: int = 1
    prefetch_max: int = 8
    gradient_accumulation_min: int = 1
    gradient_accumulation_max: int = 16
    solver_workspace_min_mib: int = 128
    solver_workspace_max_mib: int = 4096
    reserve_fraction: float = 0.05
    reserve_gib: float = 2.0
    utilization_min: float = 0.90
    utilization_max: float = 0.97
    max_oom_retries: int = 16
    convergence_window: int = 500
    convergence_energy_slope: float = 1.0e-7
    convergence_gradient: float = 1.0e-5
    convergence_update: float = 1.0e-7
    adaptive_parameter_groups: bool = True
    parameter_group_decay: float = 0.95
    parameter_group_min_scale: float = 0.25
    parameter_group_max_scale: float = 4.0
    early_stopping_enabled: bool = True
    early_stopping_min_steps: int = 10000
    early_stopping_patience: int = 10
    early_stopping_min_relative_improvement: float = 1.0e-4
    permit_partial_metrics: bool = True
    checkpoint_root: str = "runs"

    def validate(self) -> None:
        if self.mode not in {"smoke_test", "finite_horizon", "unbounded_horizon"}:
            raise ValueError("mode must be smoke_test, finite_horizon, or unbounded_horizon")
        if self.mode == "smoke_test" and not 1 <= self.max_steps <= 2:
            raise ValueError("smoke_test requires one or two steps")
        if self.mode == "finite_horizon" and self.max_steps < 1000:
            raise ValueError("finite_horizon requires at least 1000 steps")
        if self.mode == "unbounded_horizon" and self.max_steps != -1:
            raise ValueError("unbounded_horizon is represented by max_steps=-1")
        allowed_world_sizes = (1, 2, 3, 4) if self.mode == "smoke_test" else (2, 3, 4)
        if self.world_size not in allowed_world_sizes:
            raise ValueError("production world_size must be 2, 3, or 4")
        if self.spatial_size * self.view_size != self.world_size:
            raise ValueError("spatial_size * view_size must equal world_size")
        if self.device_family not in {"a6000", "a100"}:
            raise ValueError("device_family must be a6000 or a100")
        if not 0.03 <= self.reserve_fraction <= 0.08:
            raise ValueError("reserve_fraction must lie in [0.03,0.08]")
        if self.reserve_gib < 1.5:
            raise ValueError("reserve_gib must be at least 1.5 GiB")
        if not 0 < self.utilization_min <= self.utilization_max < 1:
            raise ValueError("invalid VRAM utilization interval")
        if self.validation_mode not in {
            "shared_gpu_low_priority_validation",
            "dedicated_validation_gpu",
        }:
            raise ValueError("unsupported asynchronous validation mode")
        positive = (
            self.implicit_steps,
            self.time_step,
            self.minimum_time_step,
            self.maximum_time_step,
            self.solver_retry_limit,
            self.learning_rate,
            self.minimum_learning_rate,
            self.checkpoint_interval,
            self.validation_interval,
            self.max_pending_validations,
            self.object_batch_min,
            self.object_batch_max,
            self.view_microbatch_min,
            self.view_microbatch_max,
            self.contact_chunk_min,
            self.contact_chunk_max,
            self.prefetch_min,
            self.prefetch_max,
            self.gradient_accumulation_min,
            self.gradient_accumulation_max,
            self.solver_workspace_min_mib,
            self.solver_workspace_max_mib,
            self.max_oom_retries,
            self.early_stopping_min_steps,
            self.early_stopping_patience,
        )
        if min(positive) <= 0:
            raise ValueError("long-horizon positive capacities must be positive")
        if not self.minimum_time_step <= self.time_step <= self.maximum_time_step:
            raise ValueError("initial timestep must lie inside its adaptive bounds")
        for lower, upper, name in (
            (self.object_batch_min, self.object_batch_max, "object batch"),
            (self.view_microbatch_min, self.view_microbatch_max, "view microbatch"),
            (self.contact_chunk_min, self.contact_chunk_max, "contact chunk"),
            (self.prefetch_min, self.prefetch_max, "prefetch"),
            (self.gradient_accumulation_min, self.gradient_accumulation_max, "accumulation"),
            (self.solver_workspace_min_mib, self.solver_workspace_max_mib, "solver workspace"),
        ):
            if lower > upper:
                raise ValueError(f"{name} lower bound exceeds upper bound")
        if not 0 <= self.parameter_group_decay < 1:
            raise ValueError("parameter-group decay must lie in [0,1)")
        if not 0 < self.parameter_group_min_scale <= 1 <= self.parameter_group_max_scale:
            raise ValueError("parameter-group scale bounds must bracket one")
        if self.early_stopping_min_relative_improvement < 0:
            raise ValueError("early-stopping improvement threshold must be nonnegative")

    def protocol5(self, *, batch_size: int | None = None) -> Protocol5Config:
        total = self.max_steps if self.max_steps > 0 else 2_147_483_647
        return Protocol5Config(
            world_size=self.world_size,
            spatial_size=self.spatial_size,
            view_size=self.view_size,
            device_family=self.device_family,
            lattice_shape=self.lattice_shape,
            batch_size=batch_size or self.object_batch_min,
            epochs=total,
            implicit_steps=self.implicit_steps,
            time_step=self.time_step,
            minimum_time_step=self.minimum_time_step,
            maximum_time_step=self.maximum_time_step,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            gradient_clip=self.gradient_clip,
            checkpoint_interval=self.checkpoint_interval,
            evaluation_interval=self.validation_interval,
            view_microbatch=self.view_microbatch_min,
            permit_partial_metrics=self.permit_partial_metrics,
            auto_tune_memory=False,
            memory_target_fraction=self.utilization_max,
            memory_reserve_gib=self.reserve_gib,
            max_batch_size=self.object_batch_max,
            max_view_microbatch=self.view_microbatch_max,
            checkpoint_root=self.checkpoint_root,
        )


def load_long_horizon_config(path: str | Path) -> LongHorizonConfig:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = set(LongHorizonConfig.__dataclass_fields__)
    selected = {key: item for key, item in value.items() if key in allowed}
    if "lattice_shape" in selected:
        selected["lattice_shape"] = tuple(selected["lattice_shape"])
    config = LongHorizonConfig(**selected)
    config.validate()
    return config
