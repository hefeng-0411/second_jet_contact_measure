"""Gauge-aligned EMA for balanced tensor-ring cores."""

from __future__ import annotations

import torch

from ..optimization.tensor_ring_gauge import balance_tensor_ring
from ..tensor_ring.state import TensorRingState


def _orthogonal_alignment(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cross = source.double().T @ target.double()
    left, _, right = torch.linalg.svd(cross, full_matrices=False)
    return (left @ right).to(source.dtype)


def _pack(reference: TensorRingState, cores: tuple[torch.Tensor, ...]) -> TensorRingState:
    result = TensorRingState(
        reference.layout,
        *(value.to(torch.bfloat16).contiguous() for value in cores),
        *(value.float().contiguous() for value in cores),
    )
    result.validate()
    return result


@torch.no_grad()
def align_tensor_ring(live: TensorRingState, reference: TensorRingState) -> TensorRingState:
    if live.layout != reference.layout:
        raise ValueError("tensor-ring EMA layouts differ")
    live_balanced = balance_tensor_ring(live).state
    reference_balanced = balance_tensor_ring(reference).state
    layout = live.layout
    r1, r2, r3 = layout.ranks
    outputs = [torch.zeros_like(value) for value in live.master_cores]
    for batch in range(layout.batch_size):
        gx = live_balanced.gx_master[batch, ..., :r1].reshape(-1, r1)
        gn = live_balanced.gn_master[batch, :, :r1, :r2]
        gb = live_balanced.gb_master[batch, :, :r2, :r3]
        ga = live_balanced.ga_master[batch, :, :r3]
        ref_gx = reference_balanced.gx_master[batch, ..., :r1].reshape(-1, r1)
        ref_gn = reference_balanced.gn_master[batch, :, :r1, :r2]
        ref_gb = reference_balanced.gb_master[batch, :, :r2, :r3]
        s1 = _orthogonal_alignment(gx, ref_gx)
        gx = gx @ s1
        gn = torch.einsum("ij,njk->nik", s1.T, gn)
        s2 = _orthogonal_alignment(gn.reshape(-1, r2), ref_gn.reshape(-1, r2))
        gn = torch.einsum("nij,jk->nik", gn, s2)
        gb = torch.einsum("ij,njk->nik", s2.T, gb)
        s3 = _orthogonal_alignment(gb.reshape(-1, r3), ref_gb.reshape(-1, r3))
        gb = torch.einsum("nij,jk->nik", gb, s3)
        ga = torch.einsum("ij,aj->ai", s3.T, ga)
        outputs[0][batch, ..., :r1] = gx.reshape(*layout.gx_shape[1:-1], r1)
        outputs[1][batch, :, :r1, :r2] = gn
        outputs[2][batch, :, :r2, :r3] = gb
        outputs[3][batch, :, :r3] = ga
    return _pack(live, tuple(outputs))


@torch.no_grad()
def tensor_ring_ema(
    shadow: TensorRingState,
    live: TensorRingState,
    decay: float,
) -> TensorRingState:
    if not 0 <= decay < 1:
        raise ValueError("tensor-ring EMA decay must lie in [0,1)")
    aligned = align_tensor_ring(live, shadow)
    values = tuple(
        decay * old.float() + (1 - decay) * new.float()
        for old, new in zip(shadow.master_cores, aligned.master_cores)
    )
    return _pack(shadow, values)
