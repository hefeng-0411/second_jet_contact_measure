"""FP64 evaluation metric accumulators."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MetricAccumulator:
    values: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device | str) -> "MetricAccumulator":
        return cls(torch.zeros(8, dtype=torch.float64, device=device))

    def add_psnr(
        self,
        sse: torch.Tensor,
        pixel_count: torch.Tensor,
        per_view: torch.Tensor,
    ) -> None:
        valid = torch.isfinite(per_view)
        self.values[0].add_(sse.double().sum())
        self.values[1].add_(pixel_count.double().sum())
        self.values[2].add_(per_view[valid].double().sum())
        self.values[3].add_(valid.double().sum())

    def add_ssim(self, per_view: torch.Tensor) -> None:
        valid = torch.isfinite(per_view)
        self.values[4].add_(per_view[valid].double().sum())
        self.values[5].add_(valid.double().sum())

    def add_lpips(self, per_view: torch.Tensor) -> None:
        valid = torch.isfinite(per_view)
        self.values[6].add_(per_view[valid].double().sum())
        self.values[7].add_(valid.double().sum())
