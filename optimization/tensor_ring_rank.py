"""Spectrum-driven tensor-ring rank decisions and deterministic TT rounding."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..tensor_ring.layout import TensorRingLayout
from ..tensor_ring.state import TensorRingState


def effective_rank(eigenvalues: torch.Tensor, energy_threshold: float) -> int:
    if eigenvalues.ndim != 1 or eigenvalues.numel() == 0:
        raise ValueError("rank spectrum must be a nonempty vector")
    if not 0 < energy_threshold <= 1:
        raise ValueError("rank energy threshold must lie in (0,1]")
    values = torch.clamp_min(eigenvalues.double(), 0)
    values = torch.sort(values, descending=True).values
    total = values.sum()
    if float(total) == 0:
        return 1
    cumulative = torch.cumsum(values, dim=0) / total
    return int(torch.searchsorted(cumulative, energy_threshold).item()) + 1


@dataclass
class RankSpectrumTracker:
    dimension: int
    decay: float = 0.95
    covariance: torch.Tensor | None = None
    updates: int = 0

    def update(self, gradients: torch.Tensor) -> torch.Tensor:
        if gradients.ndim != 2 or gradients.shape[1] != self.dimension:
            raise ValueError("gradient rows do not match tracked rank dimension")
        if not 0 <= self.decay < 1:
            raise ValueError("rank-spectrum decay must lie in [0,1)")
        current = gradients.double().T @ gradients.double()
        current.div_(max(gradients.shape[0], 1))
        self.covariance = (
            current
            if self.covariance is None
            else self.decay * self.covariance + (1 - self.decay) * current
        )
        self.updates += 1
        return torch.linalg.eigvalsh(self.covariance).flip(0)


@dataclass(frozen=True)
class RankAdaptationResult:
    state: TensorRingState
    old_ranks: tuple[int, int, int]
    new_ranks: tuple[int, int, int]
    relative_core_residual: float


def _pack_state(
    layout: TensorRingLayout,
    gx_logical: torch.Tensor,
    gn_logical: torch.Tensor,
    gb_logical: torch.Tensor,
    ga_logical: torch.Tensor,
) -> TensorRingState:
    masters = [
        torch.zeros(shape, dtype=torch.float32, device=gx_logical.device)
        for shape in layout.core_shapes.values()
    ]
    r1, r2, r3 = layout.ranks
    masters[0][..., :r1] = gx_logical.float()
    masters[1][:, :, :r1, :r2] = gn_logical.float()
    masters[2][:, :, :r2, :r3] = gb_logical.float()
    masters[3][:, :, :r3] = ga_logical.float()
    result = TensorRingState(
        layout,
        *(value.to(torch.bfloat16).contiguous() for value in masters),
        *(value.contiguous() for value in masters),
    )
    result.validate()
    return result


def round_tensor_ring(
    state: TensorRingState,
    target_ranks: tuple[int, int, int],
) -> RankAdaptationResult:
    state.validate()
    if len(target_ranks) != 3 or min(target_ranks) <= 0:
        raise ValueError("target tensor-ring ranks must be positive")
    layout = state.layout
    old_ranks = layout.ranks
    if any(
        target > dimension
        for target, dimension in zip(
            target_ranks,
            (
                layout.spatial_dimension,
                layout.normal_dimension * max(target_ranks[0], 1),
                layout.curvature_dimension * max(target_ranks[1], 1),
            ),
        )
    ):
        raise ValueError("target rank exceeds its matricized row dimension")
    outputs = [[], [], [], []]
    residual_numerator = 0.0
    residual_denominator = 0.0
    for batch in range(layout.batch_size):
        r1, r2, r3 = old_ranks
        t1, t2, t3 = target_ranks
        gx = state.gx_master[batch, ..., :r1].reshape(-1, r1).double()
        gn = state.gn_master[batch, :, :r1, :r2].double()
        gb = state.gb_master[batch, :, :r2, :r3].double()
        ga = state.ga_master[batch, :, :r3].double()
        u1, s1, vh1 = torch.linalg.svd(gx, full_matrices=False)
        keep1 = min(t1, s1.numel())
        gx_new = torch.zeros((gx.shape[0], t1), dtype=torch.float64, device=gx.device)
        gx_new[:, :keep1] = u1[:, :keep1]
        transfer1 = torch.zeros((t1, r1), dtype=torch.float64, device=gx.device)
        transfer1[:keep1] = s1[:keep1, None] * vh1[:keep1]
        gn_combined = torch.einsum("ij,njk->nik", transfer1, gn)
        matrix2 = gn_combined.reshape(-1, r2)
        u2, s2, vh2 = torch.linalg.svd(matrix2, full_matrices=False)
        keep2 = min(t2, s2.numel())
        gn_new = torch.zeros(
            (matrix2.shape[0], t2), dtype=torch.float64, device=gx.device
        )
        gn_new[:, :keep2] = u2[:, :keep2]
        transfer2 = torch.zeros((t2, r2), dtype=torch.float64, device=gx.device)
        transfer2[:keep2] = s2[:keep2, None] * vh2[:keep2]
        gb_combined = torch.einsum("ij,kjl->kil", transfer2, gb)
        matrix3 = gb_combined.reshape(-1, r3)
        u3, s3, vh3 = torch.linalg.svd(matrix3, full_matrices=False)
        keep3 = min(t3, s3.numel())
        gb_new = torch.zeros(
            (matrix3.shape[0], t3), dtype=torch.float64, device=gx.device
        )
        gb_new[:, :keep3] = u3[:, :keep3]
        transfer3 = torch.zeros((t3, r3), dtype=torch.float64, device=gx.device)
        transfer3[:keep3] = s3[:keep3, None] * vh3[:keep3]
        ga_new = torch.einsum("ij,aj->ai", transfer3, ga)
        discarded = (
            s1[keep1:].square().sum()
            + s2[keep2:].square().sum()
            + s3[keep3:].square().sum()
        )
        total = s1.square().sum() + s2.square().sum() + s3.square().sum()
        residual_numerator += float(discarded)
        residual_denominator += float(total)
        outputs[0].append(
            gx_new.reshape(*layout.gx_shape[1:-1], t1).float()
        )
        outputs[1].append(
            gn_new.reshape(layout.normal_dimension, t1, t2).float()
        )
        outputs[2].append(
            gb_new.reshape(layout.curvature_dimension, t2, t3).float()
        )
        outputs[3].append(ga_new.float())
    new_layout = TensorRingLayout(
        layout.batch_size,
        layout.lattice_shape,
        layout.normal_dimension,
        layout.curvature_dimension,
        layout.appearance_dimension,
        target_ranks,
    )
    packed = _pack_state(
        new_layout, *(torch.stack(values) for values in outputs)
    )
    relative = (
        residual_numerator / max(residual_denominator, 1.0e-30)
    ) ** 0.5
    return RankAdaptationResult(packed, old_ranks, target_ranks, relative)
