"""Differentiable alpha compositing over ordered contact-density samples."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VolumetricRender:
    color: torch.Tensor
    depth: torch.Tensor
    weights: torch.Tensor
    opacity: torch.Tensor


def volumetric_render(
    density: torch.Tensor,
    color: torch.Tensor,
    depths: torch.Tensor,
    intervals: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> VolumetricRender:
    if density.shape != depths.shape or density.shape != intervals.shape:
        raise ValueError("density, depths, and intervals must share [...,K] shape")
    if color.shape[:-1] != density.shape or color.shape[-1] != 3:
        raise ValueError("sample colors must have shape [...,K,3]")
    if bool((intervals < 0).any()):
        raise ValueError("ray intervals must be nonnegative")
    alpha = 1 - torch.exp(-torch.nn.functional.softplus(density.float()) * intervals.float())
    one_minus = torch.clamp(1 - alpha, min=0, max=1)
    prefix = torch.cat((torch.ones_like(one_minus[..., :1]), one_minus[..., :-1]), dim=-1)
    transmittance = torch.cumprod(prefix, dim=-1)
    weights = transmittance * alpha
    rendered_color = torch.sum(weights[..., None] * color.float(), dim=-2)
    opacity = weights.sum(dim=-1)
    rendered_depth = torch.sum(weights * depths.float(), dim=-1) / (opacity + epsilon)
    return VolumetricRender(rendered_color, rendered_depth, weights, opacity)
