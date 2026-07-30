"""Exact 11×11 Gaussian-window SSIM."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def gaussian_kernel(
    *,
    size: int = 11,
    sigma: float = 1.5,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if size != 11 or sigma != 1.5:
        raise ValueError("Protocol 5 SSIM requires size=11 and sigma=1.5")
    coordinate = torch.arange(size, device=device, dtype=dtype) - size // 2
    one_dimensional = torch.exp(-coordinate.square() / (2 * sigma**2))
    one_dimensional.div_(one_dimensional.sum())
    kernel = one_dimensional[:, None] * one_dimensional[None, :]
    return kernel


def ssim_map(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("SSIM images must share shape [N,C,H,W]")
    channels = prediction.shape[1]
    kernel = gaussian_kernel(
        device=prediction.device,
        dtype=prediction.dtype,
    ).expand(channels, 1, 11, 11)
    left = functional.pad(prediction, (5, 5, 5, 5), mode="reflect")
    right = functional.pad(target, (5, 5, 5, 5), mode="reflect")

    def filter_image(value: torch.Tensor) -> torch.Tensor:
        return functional.conv2d(value, kernel, groups=channels)

    mean_left = filter_image(left)
    mean_right = filter_image(right)
    variance_left = filter_image(left.square()) - mean_left.square()
    variance_right = filter_image(right.square()) - mean_right.square()
    covariance = filter_image(left * right) - mean_left * mean_right
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2 * mean_left * mean_right + c1) * (2 * covariance + c2)
    denominator = (
        mean_left.square() + mean_right.square() + c1
    ) * (variance_left + variance_right + c2)
    return numerator / denominator


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity_mask: torch.Tensor,
) -> torch.Tensor:
    values = ssim_map(prediction.float(), target.float())
    mask = validity_mask
    if mask.ndim == 1:
        mask = mask[:, None, None, None]
    mask = mask.expand_as(values).float()
    count = mask.sum(dim=(1, 2, 3))
    return torch.where(
        count > 0,
        (values * mask).sum(dim=(1, 2, 3)) / torch.clamp(count, min=1),
        torch.full_like(count, torch.nan),
    )
