"""Frozen local AlexNet LPIPS v0.1 implementation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import alexnet


class LocalLPIPSAlex(nn.Module):
    def __init__(
        self,
        *,
        alexnet_parameter_path: str | Path,
        linear_parameter_path: str | Path,
    ) -> None:
        super().__init__()
        alex_path = Path(alexnet_parameter_path)
        linear_path = Path(linear_parameter_path)
        if not alex_path.is_file():
            raise FileNotFoundError(f"AlexNet parameters unavailable: {alex_path}")
        if not linear_path.is_file():
            raise FileNotFoundError(f"LPIPS parameters unavailable: {linear_path}")
        network = alexnet(weights=None)
        state = torch.load(alex_path, map_location="cpu", weights_only=False)
        network.load_state_dict(state)
        features = network.features
        self.slices = nn.ModuleList(
            [
                nn.Sequential(*features[0:2]),
                nn.Sequential(*features[2:5]),
                nn.Sequential(*features[5:8]),
                nn.Sequential(*features[8:10]),
                nn.Sequential(*features[10:12]),
            ]
        )
        channels = [64, 192, 384, 256, 256]
        weights = torch.load(linear_path, map_location="cpu", weights_only=False)
        self.linear = nn.ModuleList(
            [nn.Conv2d(channel, 1, 1, bias=False) for channel in channels]
        )
        for index, layer in enumerate(self.linear):
            key = f"lin{index}.model.1.weight"
            if key not in weights or weights[key].shape != layer.weight.shape:
                raise RuntimeError(f"LPIPS linear parameter mismatch: {key}")
            layer.weight.data.copy_(weights[key])
        self.register_buffer(
            "shift",
            torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None],
        )
        self.register_buffer(
            "scale",
            torch.tensor([0.458, 0.448, 0.450])[None, :, None, None],
        )
        self.requires_grad_(False)
        self.eval()

    @staticmethod
    def _normalize(value: torch.Tensor) -> torch.Tensor:
        return value / torch.sqrt(value.square().sum(dim=1, keepdim=True) + 1.0e-10)

    def _features(self, value: torch.Tensor) -> list[torch.Tensor]:
        output = []
        current = (value - self.shift) / self.scale
        for layer in self.slices:
            current = layer(current)
            output.append(current)
        return output

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.shape != target.shape or prediction.ndim != 4:
            raise ValueError("LPIPS inputs must share shape [N,3,H,W]")
        if prediction.shape[1] != 3:
            raise ValueError("LPIPS inputs require three channels")
        left = self._features(2 * prediction.float() - 1)
        right = self._features(2 * target.float() - 1)
        result = torch.zeros(prediction.shape[0], device=prediction.device)
        for feature_left, feature_right, linear in zip(left, right, self.linear):
            difference = (
                self._normalize(feature_left) - self._normalize(feature_right)
            ).square()
            result.add_(linear(difference).mean(dim=(1, 2, 3)))
        return result
