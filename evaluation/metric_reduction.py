"""Fixed-tensor distributed metric reduction and view-table assembly."""

from __future__ import annotations

import torch
import torch.distributed as dist

from .metric_accumulator import MetricAccumulator


def reduce_accumulator(
    accumulator: MetricAccumulator,
    *,
    distributed: bool = True,
) -> dict[str, float]:
    values = accumulator.values.clone()
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    sse, pixels, psnr_sum, psnr_count, ssim_sum, ssim_count, lpips_sum, lpips_count = values
    global_psnr = -10 * torch.log10(
        sse / torch.clamp(pixels, min=1)
    )
    return {
        "global_pixel_weighted_psnr": float(global_psnr),
        "mean_per_view_psnr": float(psnr_sum / torch.clamp(psnr_count, min=1)),
        "mean_ssim": float(ssim_sum / torch.clamp(ssim_count, min=1)),
        "mean_lpips": float(lpips_sum / torch.clamp(lpips_count, min=1)),
        "valid_image_count": int(psnr_count),
        "valid_pixel_count": int(pixels),
        "lpips_count": int(lpips_count),
    }


def assemble_per_view_table(
    local_table: torch.Tensor,
    ownership: torch.Tensor,
) -> torch.Tensor:
    if local_table.ndim != 2 or local_table.shape[1] != 4:
        raise ValueError("per-view metric table must have shape [N,4]")
    if ownership.shape != (local_table.shape[0],):
        raise ValueError("per-view ownership mask must have shape [N]")
    table = local_table * ownership[:, None]
    owners = ownership.to(torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(table, op=dist.ReduceOp.SUM)
        dist.all_reduce(owners, op=dist.ReduceOp.SUM)
    if not bool(torch.all(owners == 1)):
        raise RuntimeError("every evaluation view must have exactly one metric owner")
    return table
