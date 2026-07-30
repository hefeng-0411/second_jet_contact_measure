"""Owned and globally normalized Protocol 5 training objective."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range

@dataclass(frozen=True)
class ObjectiveConfig:
    path_weight: float = 0.1
    residual_weight: float = 1.0
    chain_weight: float = 1.0
    skew_weight: float = 1.0
    path_weights: tuple[float] = (1.0,)

    def validate(self) -> None:
        if min(
            self.path_weight,
            self.residual_weight,
            self.chain_weight,
            self.skew_weight,
        ) < 0:
            raise ValueError("objective weights must be nonnegative")
        if not self.path_weights or min(self.path_weights) < 0:
            raise ValueError("path weights must be nonnegative and nonempty")
        if abs(sum(self.path_weights) - 1.0) > 1.0e-7:
            raise ValueError("path weights must sum to one")


@dataclass(frozen=True)
class TrainingObjective:
    terminal: torch.Tensor
    path: torch.Tensor
    residual: torch.Tensor
    chain: torch.Tensor
    skew: torch.Tensor
    total: torch.Tensor
    valid_energy_count: torch.Tensor
    valid_state_count: torch.Tensor


@profile_range("P5 loss")
def assemble_objective(
    terminal_energy: torch.Tensor,
    path_energies: list[torch.Tensor] | tuple[torch.Tensor],
    residual_squared_norms: list[torch.Tensor] | tuple[torch.Tensor],
    chain_defects: list[torch.Tensor] | tuple[torch.Tensor],
    skew_defects: list[torch.Tensor] | tuple[torch.Tensor],
    *,
    valid_energy_count: torch.Tensor,
    valid_state_count: torch.Tensor,
    config: ObjectiveConfig,
    owns_observation: bool = True,
    owns_spatial: bool = True,
    owns_global: bool = True,
    valid_sample_count: torch.Tensor | float = 1.0,
) -> TrainingObjective:
    config.validate()
    if len(path_energies) != len(config.path_weights):
        raise ValueError("path energies and fixed path weights differ in length")
    step_count = len(residual_squared_norms)
    if step_count == 0:
        raise ValueError("at least one implicit step is required")
    if not (
        len(chain_defects) == step_count
        and len(skew_defects) == step_count
    ):
        raise ValueError("implicit diagnostics differ in length")
    energy_count = torch.clamp(valid_energy_count.float(), min=1)
    state_count = torch.clamp(valid_state_count.float(), min=1)
    sample_count = torch.clamp(
        torch.as_tensor(
            valid_sample_count,
            dtype=torch.float32,
            device=terminal_energy.device,
        ),
        min=1,
    )
    observation_owner = float(owns_observation)
    spatial_owner = float(owns_spatial)
    global_owner = float(owns_global)
    terminal = terminal_energy.float() / energy_count * observation_owner
    path = sum(
        weight * value.float() / energy_count
        for weight, value in zip(config.path_weights, path_energies)
    ) * observation_owner
    residual = (
        sum(value.float() / state_count for value in residual_squared_norms)
        / step_count
        * spatial_owner
    )
    chain = (
        sum((value.float() / sample_count).square() for value in chain_defects)
        / step_count
        * global_owner
    )
    skew = (
        sum((value.float() / sample_count).square() for value in skew_defects)
        / step_count
        * global_owner
    )
    total = (
        terminal
        + config.path_weight * path
        + config.residual_weight * residual
        + config.chain_weight * chain
        + config.skew_weight * skew
    )
    return TrainingObjective(
        terminal,
        path,
        residual,
        chain,
        skew,
        total,
        valid_energy_count,
        valid_state_count,
    )
