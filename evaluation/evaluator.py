"""Evaluation metric execution and contract output."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import torch

from ..profiling.nvtx import profile_range
from .lpips_metric import LocalLPIPSAlex
from .metric_accumulator import MetricAccumulator
from .metric_reduction import reduce_accumulator
from .psnr import psnr
from .ssim import ssim


def _synchronized_time(reference: torch.Tensor) -> float:
    if reference.is_cuda:
        torch.cuda.synchronize(reference.device)
    return time.perf_counter()


@profile_range("P5 metrics")
def evaluate_images(
    prediction: torch.Tensor,
    target: torch.Tensor,
    validity_mask: torch.Tensor,
    *,
    lpips_metric: LocalLPIPSAlex | None,
    permit_partial_metrics: bool,
    distributed_reduction: bool = True,
) -> tuple[dict[str, float | str], torch.Tensor]:
    with torch.no_grad():
        psnr_start = _synchronized_time(prediction)
        psnr_result = psnr(prediction, target, validity_mask)
        psnr_seconds = _synchronized_time(prediction) - psnr_start
        ssim_start = _synchronized_time(prediction)
        ssim_values = ssim(prediction, target, validity_mask)
        ssim_seconds = _synchronized_time(prediction) - ssim_start
        lpips_start = _synchronized_time(prediction)
        if lpips_metric is None:
            if not permit_partial_metrics:
                raise RuntimeError("LPIPS metric parameters are unavailable")
            lpips_values = torch.full_like(ssim_values, torch.nan)
            lpips_status = "unavailable"
        else:
            lpips_values = lpips_metric(prediction, target)
            view_valid = validity_mask
            if view_valid.ndim > 1:
                view_valid = view_valid.reshape(view_valid.shape[0], -1).any(dim=1)
            lpips_values = torch.where(
                view_valid,
                lpips_values,
                torch.full_like(lpips_values, torch.nan),
            )
            lpips_status = "measured"
        lpips_seconds = _synchronized_time(prediction) - lpips_start
        accumulator = MetricAccumulator.allocate(prediction.device)
        accumulator.add_psnr(
            psnr_result.sse,
            psnr_result.pixel_count,
            psnr_result.per_view,
        )
        accumulator.add_ssim(ssim_values)
        accumulator.add_lpips(lpips_values)
        reduction_start = _synchronized_time(prediction)
        metrics = reduce_accumulator(
            accumulator,
            distributed=distributed_reduction,
        )
        reduction_seconds = _synchronized_time(prediction) - reduction_start
        metrics["lpips_status"] = lpips_status
        metrics["PSNR_time"] = psnr_seconds
        metrics["SSIM_time"] = ssim_seconds
        metrics["LPIPS_time"] = lpips_seconds
        metrics["metric_reduction_time"] = reduction_seconds
        table = torch.stack(
            (
                torch.arange(prediction.shape[0], device=prediction.device),
                psnr_result.per_view,
                ssim_values,
                lpips_values,
            ),
            dim=1,
        )
    return metrics, table


def write_evaluation_output(
    root: str | Path,
    *,
    uid: str,
    manifold: str,
    metrics: dict,
    per_view_table: torch.Tensor,
    render_manifest: dict,
) -> Path:
    output = Path(root) / uid / manifold
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("metrics.json", metrics),
        ("render_manifest.json", render_manifest),
    ):
        path = output / name
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    table_path = output / "per_view_metrics.pt"
    with table_path.open("wb") as handle:
        torch.save(per_view_table.detach().cpu(), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return output
