"""Foreach multi-tensor AdamW proposal preserving two-phase commit."""

from __future__ import annotations

import torch

from ..training.adamw import AdamWConfig, AdamWProposal
from ..training.parameter_partition import ParameterPartition


def foreach_adamw_proposal(
    partition: ParameterPartition,
    first_moments: dict[str, torch.Tensor],
    second_moments: dict[str, torch.Tensor],
    *,
    step: int,
    config: AdamWConfig,
    learning_rate: float | None = None,
) -> AdamWProposal:
    config.validate()
    if step <= 0:
        raise ValueError("AdamW proposal step must be positive")
    rate = config.learning_rate if learning_rate is None else learning_rate
    if rate <= 0:
        raise ValueError("learning rate must be positive")
    items = list(partition.all)
    gradients = [
        torch.zeros_like(item.master)
        if item.master.grad is None
        else item.master.grad.float()
        for item in items
    ]
    first_old = [first_moments[item.name] for item in items]
    second_old = [second_moments[item.name] for item in items]
    first_new = torch._foreach_mul(first_old, config.beta1)
    torch._foreach_add_(
        first_new,
        gradients,
        alpha=1 - config.beta1,
    )
    squared = torch._foreach_mul(gradients, gradients)
    second_new = torch._foreach_mul(second_old, config.beta2)
    torch._foreach_add_(
        second_new,
        squared,
        alpha=1 - config.beta2,
    )
    corrected_first = torch._foreach_div(
        first_new, 1 - config.beta1**step
    )
    corrected_second = torch._foreach_div(
        second_new, 1 - config.beta2**step
    )
    denominators = torch._foreach_sqrt(corrected_second)
    torch._foreach_add_(denominators, config.epsilon)
    updates = torch._foreach_div(corrected_first, denominators)
    torch._foreach_mul_(updates, -rate)
    decay = torch._foreach_mul(
        [item.master for item in items],
        -rate * config.weight_decay,
    )
    torch._foreach_add_(updates, decay)
    parameters = torch._foreach_add(
        [item.master for item in items], updates
    )
    parameter_map = {}
    first_map = {}
    second_map = {}
    for item, parameter, first, second in zip(
        items, parameters, first_new, second_new
    ):
        if item.padded_mask is not None:
            parameter = parameter.masked_fill(~item.padded_mask, 0)
            first = first.masked_fill(~item.padded_mask, 0)
            second = second.masked_fill(~item.padded_mask, 0)
        parameter_map[item.name] = parameter.detach().contiguous()
        first_map[item.name] = first.detach().contiguous()
        second_map[item.name] = second.detach().contiguous()
    return AdamWProposal(step, parameter_map, first_map, second_map)
