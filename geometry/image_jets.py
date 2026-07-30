"""Direct PyTorch construction of second RGB image jets."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
import torch.nn.functional as functional

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class DerivativeKernels:
    """Centered first- and second-derivative stencils."""

    first: torch.Tensor
    second: torch.Tensor


def derivative_kernels(device: torch.device | str = "cpu") -> DerivativeKernels:
    """Return FP32 stencils satisfying the exact moment constraints."""
    first = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float32, device=device)
    second = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float32, device=device)
    return DerivativeKernels(first, second)


def _axis_convolution(images: torch.Tensor, kernel: torch.Tensor, axis: str) -> torch.Tensor:
    channels = images.shape[1]
    if axis == "x":
        padded = functional.pad(images, (1, 1, 0, 0), mode="replicate")
        weight = kernel.view(1, 1, 1, 3).expand(channels, 1, 1, 3).contiguous()
    elif axis == "y":
        padded = functional.pad(images, (0, 0, 1, 1), mode="replicate")
        weight = kernel.view(1, 1, 3, 1).expand(channels, 1, 3, 1).contiguous()
    else:
        raise TensorLayoutError(
            f"field=derivative axis; observed={axis}; required invariant=x or y"
        )
    return functional.conv2d(padded, weight, groups=channels).contiguous()


def second_image_jet_reference(images: torch.Tensor) -> torch.Tensor:
    """Return FP32 ``[N,18,H,W]`` ordered ``I,Ix,Iy,Ixx,Ixy,Iyy``."""
    if images.ndim != 4 or images.shape[1] != 3 or not images.dtype.is_floating_point:
        raise TensorLayoutError(
            f"tensor=images; observed shape={tuple(images.shape)}, dtype={images.dtype}; "
            "required invariant=floating [N,3,H,W]"
        )
    source = images.float().contiguous()
    kernels = derivative_kernels(source.device)
    dx = _axis_convolution(source, kernels.first, "x")
    dy = _axis_convolution(source, kernels.first, "y")
    dxx = _axis_convolution(source, kernels.second, "x")
    dxy = _axis_convolution(dx, kernels.first, "y")
    dyy = _axis_convolution(source, kernels.second, "y")
    return torch.cat((source, dx, dy, dxx, dxy, dyy), dim=1).contiguous()


@profile_range("P1 image jets")
def pack_second_image_jets(
    images: torch.Tensor,
    depth_metric: torch.Tensor,
    confidence: torch.Tensor,
    ray_consistency: torch.Tensor,
    conditioning: torch.Tensor,
) -> torch.Tensor:
    """Pack BF16 ``[N*H*W,32]`` with 22 logical features and zero padding."""
    jet = second_image_jet_reference(images)
    n, _, height, width = jet.shape
    auxiliaries = (depth_metric, confidence, ray_consistency)
    if any(tensor.shape != (n, height, width) for tensor in auxiliaries):
        raise TensorLayoutError(
            f"field=jet auxiliaries; observed shapes={[tuple(t.shape) for t in auxiliaries]}; "
            f"required invariant={(n, height, width)}"
        )
    if conditioning.shape != (n,) or conditioning.dtype != torch.bool:
        raise TensorLayoutError(
            f"field=conditioning; observed shape={tuple(conditioning.shape)}, "
            f"dtype={conditioning.dtype}; required invariant=BOOL [N]"
        )
    condition_plane = conditioning[:, None, None].expand(n, height, width).float()
    logical = torch.cat(
        (
            jet,
            depth_metric[:, None],
            confidence[:, None],
            ray_consistency[:, None],
            condition_plane[:, None],
        ),
        dim=1,
    )
    rows = logical.permute(0, 2, 3, 1).reshape(-1, 22).contiguous()
    packed = torch.zeros((rows.shape[0], 32), dtype=torch.bfloat16, device=rows.device)
    packed[:, :22] = rows.to(torch.bfloat16)
    return packed.contiguous()
