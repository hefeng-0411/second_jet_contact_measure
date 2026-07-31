"""FP32 direct AdamW with nonmutating proposal construction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .parameter_partition import ParameterPartition


@dataclass(frozen=True)
class AdamWConfig:
    learning_rate: float = 1.0e-3
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1.0e-8
    weight_decay: float = 1.0e-2

    def validate(self) -> None:
        if self.learning_rate <= 0 or self.epsilon <= 0 or self.weight_decay < 0:
            raise ValueError("invalid AdamW scalar configuration")
        if not (0 <= self.beta1 < 1 and 0 <= self.beta2 < 1):
            raise ValueError("AdamW betas must lie in [0,1)")


@dataclass(frozen=True)
class AdamWProposal:
    step: int
    parameters: dict[str, torch.Tensor]
    first_moments: dict[str, torch.Tensor]
    second_moments: dict[str, torch.Tensor]

    def finite(self) -> bool:
        values = (
            list(self.parameters.values())
            + list(self.first_moments.values())
            + list(self.second_moments.values())
        )
        return all(bool(torch.isfinite(value).all()) for value in values)


class DirectAdamW:
    def __init__(
        self,
        partition: ParameterPartition,
        config: AdamWConfig | None = None,
    ) -> None:
        self.partition = partition
        self.config = config or AdamWConfig()
        self.config.validate()
        self.step_number = 0
        self.first_moments = {
            item.name: torch.zeros_like(item.master) for item in partition.all
        }
        self.second_moments = {
            item.name: torch.zeros_like(item.master) for item in partition.all
        }

    def propose(
        self,
        *,
        learning_rate: float | dict[str, float] | None = None,
    ) -> AdamWProposal:
        step = self.step_number + 1
        parameters: dict[str, torch.Tensor] = {}
        first: dict[str, torch.Tensor] = {}
        second: dict[str, torch.Tensor] = {}
        for item in self.partition.all:
            rate = (
                self.config.learning_rate
                if learning_rate is None
                else learning_rate[item.name]
                if isinstance(learning_rate, dict)
                else learning_rate
            )
            if rate <= 0:
                raise ValueError("learning rate must be positive")
            gradient = (
                torch.zeros_like(item.master)
                if item.master.grad is None
                else item.master.grad.float()
            )
            proposed_first = (
                self.config.beta1 * self.first_moments[item.name]
                + (1 - self.config.beta1) * gradient
            )
            proposed_second = (
                self.config.beta2 * self.second_moments[item.name]
                + (1 - self.config.beta2) * gradient.square()
            )
            corrected_first = proposed_first / (1 - self.config.beta1**step)
            corrected_second = proposed_second / (1 - self.config.beta2**step)
            update = (
                -rate
                * corrected_first
                / (torch.sqrt(corrected_second) + self.config.epsilon)
                - rate * self.config.weight_decay * item.master
            )
            candidate = (item.master + update).contiguous()
            if item.padded_mask is not None:
                candidate = candidate.masked_fill(~item.padded_mask, 0)
                proposed_first = proposed_first.masked_fill(~item.padded_mask, 0)
                proposed_second = proposed_second.masked_fill(~item.padded_mask, 0)
            parameters[item.name] = candidate.detach()
            first[item.name] = proposed_first.detach().contiguous()
            second[item.name] = proposed_second.detach().contiguous()
        return AdamWProposal(step, parameters, first, second)

    def commit(self, proposal: AdamWProposal) -> None:
        if proposal.step != self.step_number + 1:
            raise ValueError("AdamW proposal step is not the next logical step")
        if not proposal.finite():
            raise FloatingPointError("AdamW proposal is nonfinite")
        with torch.no_grad():
            for item in self.partition.all:
                item.master.copy_(proposal.parameters[item.name])
                self.first_moments[item.name].copy_(proposal.first_moments[item.name])
                self.second_moments[item.name].copy_(proposal.second_moments[item.name])
        self.step_number = proposal.step

    def state_dict(self) -> dict:
        return {
            "step": self.step_number,
            "config": {
                "learning_rate": self.config.learning_rate,
                "beta1": self.config.beta1,
                "beta2": self.config.beta2,
                "epsilon": self.config.epsilon,
                "weight_decay": self.config.weight_decay,
            },
            "first_moments": self.first_moments,
            "second_moments": self.second_moments,
        }

    def load_state_dict(self, state: dict) -> None:
        step = int(state["step"])
        if step < 0:
            raise ValueError("optimizer step must be nonnegative")
        for item in self.partition.all:
            self.first_moments[item.name].copy_(state["first_moments"][item.name])
            self.second_moments[item.name].copy_(state["second_moments"][item.name])
        self.step_number = step
