"""Moment-driven deterministic initialization of all padded tensor-ring cores."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..profiling.nvtx import profile_range
from ..errors import TensorLayoutError
from .layout import TensorRingLayout
from .state import TensorRingState


@dataclass(frozen=True)
class InitializationParameters:
    """Explicit initialization maps and biases for the four cores."""

    ux: torch.Tensor
    bx: torch.Tensor
    un: torch.Tensor
    bn: torch.Tensor
    ub: torch.Tensor
    bb: torch.Tensor
    ua: torch.Tensor
    ba: torch.Tensor


def make_initialization_parameters(
    layout: TensorRingLayout,
    feature_dimension: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    scale: float = 0.05,
) -> InitializationParameters:
    """Create explicit deterministic parameters from one CPU generator."""
    layout.validate()
    if feature_dimension <= 0 or scale <= 0:
        raise ValueError("feature_dimension and scale must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    r1, r2, r3 = layout.ranks

    def sample(shape: tuple[int, ...]) -> torch.Tensor:
        return (
            torch.randn(shape, generator=generator, dtype=torch.float32)
            * (scale / math.sqrt(feature_dimension))
        ).to(device)

    return InitializationParameters(
        sample((feature_dimension, r1)),
        torch.zeros(r1, dtype=torch.float32, device=device),
        sample((r1, feature_dimension, r2)),
        torch.zeros((r1, r2), dtype=torch.float32, device=device),
        sample((r2, feature_dimension, r3)),
        torch.zeros((r2, r3), dtype=torch.float32, device=device),
        sample((r3, feature_dimension)),
        torch.zeros(r3, dtype=torch.float32, device=device),
    )


def _check_moment(
    name: str,
    value: torch.Tensor,
    shape: tuple[int, int, int],
) -> None:
    if value.shape != shape or not value.dtype.is_floating_point:
        raise TensorLayoutError(
            f"tensor={name}; observed shape={tuple(value.shape)}, dtype={value.dtype}; "
            f"required floating {shape}"
        )


@profile_range("P2 tensor-ring initialization")
def initialize_tensor_ring(
    layout: TensorRingLayout,
    spatial_moment: torch.Tensor,
    normal_moment: torch.Tensor,
    curvature_moment: torch.Tensor,
    appearance_moment: torch.Tensor,
    parameters: InitializationParameters,
) -> TensorRingState:
    """Initialize ``C0=(Gx0,Gn0,GB0,Ga0)`` without a joint coefficient tensor."""
    layout.validate()
    feature_dimension = spatial_moment.shape[-1]
    _check_moment(
        "spatial_moment",
        spatial_moment,
        (layout.batch_size, layout.spatial_dimension, feature_dimension),
    )
    _check_moment(
        "normal_moment",
        normal_moment,
        (layout.batch_size, layout.normal_dimension, feature_dimension),
    )
    _check_moment(
        "curvature_moment",
        curvature_moment,
        (layout.batch_size, layout.curvature_dimension, feature_dimension),
    )
    _check_moment(
        "appearance_moment",
        appearance_moment,
        (layout.batch_size, layout.appearance_dimension, feature_dimension),
    )
    r1, r2, r3 = layout.ranks
    expected_parameters = {
        "ux": (feature_dimension, r1),
        "bx": (r1,),
        "un": (r1, feature_dimension, r2),
        "bn": (r1, r2),
        "ub": (r2, feature_dimension, r3),
        "bb": (r2, r3),
        "ua": (r3, feature_dimension),
        "ba": (r3,),
    }
    for name, expected in expected_parameters.items():
        observed = getattr(parameters, name)
        if observed.shape != expected:
            raise TensorLayoutError(
                f"tensor=initialization.{name}; observed={tuple(observed.shape)}; "
                f"required={expected}"
            )
    device = spatial_moment.device
    if any(
        moment.device != device
        for moment in (normal_moment, curvature_moment, appearance_moment)
    ):
        raise TensorLayoutError("all initialization moments must share one device")
    p1, p2, p3 = layout.padded_ranks
    gx = torch.zeros(layout.gx_shape, dtype=torch.float32, device=device)
    gn = torch.zeros(layout.gn_shape, dtype=torch.float32, device=device)
    gb = torch.zeros(layout.gb_shape, dtype=torch.float32, device=device)
    ga = torch.zeros(layout.ga_shape, dtype=torch.float32, device=device)
    gx_logical = (
        torch.einsum("bid,da->bia", spatial_moment.float(), parameters.ux.float())
        + parameters.bx.float()
    )
    nx, ny, nz = layout.lattice_shape
    gx[..., :r1] = gx_logical.reshape(
        layout.batch_size, nz, ny, nx, r1
    )
    gn[:, :, :r1, :r2] = (
        torch.einsum(
            "bjd,adc->bjac",
            normal_moment.float(),
            parameters.un.float(),
        )
        + parameters.bn.float()[None, None]
    )
    gb[:, :, :r2, :r3] = (
        torch.einsum(
            "bkd,cdg->bkcg",
            curvature_moment.float(),
            parameters.ub.float(),
        )
        + parameters.bb.float()[None, None]
    )
    ga[:, :, :r3] = (
        torch.einsum(
            "bad,gd->bag",
            appearance_moment.float(),
            parameters.ua.float(),
        )
        + parameters.ba.float()[None, None]
    )
    state = TensorRingState(
        layout,
        gx.to(torch.bfloat16).contiguous(),
        gn.to(torch.bfloat16).contiguous(),
        gb.to(torch.bfloat16).contiguous(),
        ga.to(torch.bfloat16).contiguous(),
        gx.contiguous(),
        gn.contiguous(),
        gb.contiguous(),
        ga.contiguous(),
    )
    state.validate()
    return state
