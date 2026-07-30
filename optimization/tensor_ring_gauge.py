"""Deterministic QR gauge balancing for the existing tensor-ring cores."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..tensor_ring.state import TensorRingState


@dataclass(frozen=True)
class GaugeBalanceResult:
    state: TensorRingState
    condition_numbers_before: tuple[float, float, float]
    condition_numbers_after: tuple[float, float, float]


def _positive_diagonal_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.diagonal(r)
    signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
    return q * signs.unsqueeze(0), r * signs.unsqueeze(1)


def _condition(matrix: torch.Tensor) -> float:
    singular = torch.linalg.svdvals(matrix.double())
    maximum = float(singular.max())
    minimum = float(singular.min())
    return maximum / max(minimum, torch.finfo(torch.float64).eps)


def balance_tensor_ring(state: TensorRingState) -> GaugeBalanceResult:
    state.validate()
    layout = state.layout
    r1, r2, r3 = layout.ranks
    p1, p2, p3 = layout.padded_ranks
    gx_source, gn_source, gb_source, ga_source = state.master_cores
    gx_result = torch.zeros_like(gx_source)
    gn_result = torch.zeros_like(gn_source)
    gb_result = torch.zeros_like(gb_source)
    ga_result = torch.zeros_like(ga_source)
    before_values = [[], [], []]
    after_values = [[], [], []]
    for batch in range(layout.batch_size):
        gx = gx_source[batch, ..., :r1].reshape(-1, r1).double()
        gn = gn_source[batch, :, :r1, :r2].double()
        gb = gb_source[batch, :, :r2, :r3].double()
        ga = ga_source[batch, :, :r3].double()
        before_values[0].append(_condition(gx))
        before_values[1].append(_condition(gn.reshape(-1, r2)))
        before_values[2].append(_condition(gb.reshape(-1, r3)))
        gx_q, gx_r = _positive_diagonal_qr(gx)
        gn = torch.einsum("ij,njk->nik", gx_r, gn)
        gn_q, gn_r = _positive_diagonal_qr(gn.reshape(-1, r2))
        gn = gn_q.reshape(layout.normal_dimension, r1, r2)
        gb = torch.einsum("ij,kjl->kil", gn_r, gb)
        gb_q, gb_r = _positive_diagonal_qr(gb.reshape(-1, r3))
        gb = gb_q.reshape(layout.curvature_dimension, r2, r3)
        ga = torch.einsum("ij,aj->ai", gb_r, ga)
        after_values[0].append(_condition(gx_q))
        after_values[1].append(_condition(gn.reshape(-1, r2)))
        after_values[2].append(_condition(gb.reshape(-1, r3)))
        gx_result[batch, ..., :r1] = gx_q.reshape(
            *layout.gx_shape[1:-1], r1
        ).float()
        gn_result[batch, :, :r1, :r2] = gn.float()
        gb_result[batch, :, :r2, :r3] = gb.float()
        ga_result[batch, :, :r3] = ga.float()
    balanced = TensorRingState(
        layout,
        gx_result.to(torch.bfloat16).contiguous(),
        gn_result.to(torch.bfloat16).contiguous(),
        gb_result.to(torch.bfloat16).contiguous(),
        ga_result.to(torch.bfloat16).contiguous(),
        gx_result.contiguous(),
        gn_result.contiguous(),
        gb_result.contiguous(),
        ga_result.contiguous(),
    )
    balanced.validate()
    return GaugeBalanceResult(
        balanced,
        tuple(max(values) for values in before_values),
        tuple(max(values) for values in after_values),
    )
