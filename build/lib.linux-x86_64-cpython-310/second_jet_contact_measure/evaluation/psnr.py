"""Pixel-weighted and mean-per-view PSNR."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PSNRResult:
    per_view: torch.Tensor
    sse: torch.Tensor
    pixel_count: torch.Tensor
    mean_per_view: torch.Tensor
    global_pixel_weighted: torch.Tensor


def psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity_mask: torch.Tensor,
    *,
    accumulation_dtype: torch.dtype = torch.float64,
) -> PSNRResult:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("PSNR images must share shape [N,C,H,W]")
    if validity_mask.shape not in {
        prediction.shape,
        (prediction.shape[0], 1, prediction.shape[2], prediction.shape[3]),
        (prediction.shape[0],),
    }:
        raise ValueError("PSNR validity mask shape is incompatible")
    mask = validity_mask
    if mask.ndim == 1:
        mask = mask[:, None, None, None]
    mask = mask.expand_as(prediction).to(accumulation_dtype)
    error = (prediction.to(accumulation_dtype) - target.to(accumulation_dtype)).square()
    sse = (error * mask).sum(dim=(1, 2, 3))
    count = mask.sum(dim=(1, 2, 3))
    valid = count > 0
    mse = torch.where(valid, sse / torch.clamp(count, min=1), torch.full_like(sse, torch.nan))
    per_view = torch.where(
        valid,
        -10 * torch.log10(mse),
        torch.full_like(mse, torch.nan),
    )
    mean = per_view[valid].mean() if valid.any() else torch.full((), torch.nan, device=prediction.device)
    total_sse = sse.sum()
    total_count = count.sum()
    global_value = -10 * torch.log10(
        total_sse / torch.clamp(total_count, min=1)
    )
    return PSNRResult(per_view, sse, count, mean, global_value)
