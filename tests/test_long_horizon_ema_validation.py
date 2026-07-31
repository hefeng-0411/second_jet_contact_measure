from __future__ import annotations

from pathlib import Path
import time

import torch

from second_jet_contact_measure.ema.tensor_ring import tensor_ring_ema
from second_jet_contact_measure.optimization.tensor_ring_gauge import balance_tensor_ring
from second_jet_contact_measure.tensor_ring.contraction import contract_log_density
from second_jet_contact_measure.validation_async.promotion import PromotionManager
from second_jet_contact_measure.validation_async.queue import ValidationQueue, ValidationRequest

from .protocol6_helpers import ring_state_and_inputs


def test_gauge_aligned_tensor_ring_ema_preserves_equivalent_contraction():
    shadow, inputs = ring_state_and_inputs()
    live = balance_tensor_ring(shadow).state
    averaged = tensor_ring_ema(shadow, live, decay=0.9)
    before = contract_log_density(shadow, inputs).log_density
    after = contract_log_density(averaged, inputs).log_density
    relative = torch.linalg.vector_norm(after - before) / (1 + torch.linalg.vector_norm(before))
    assert float(relative) < 3.0e-5


def _validation(checkpoint, step, **overrides):
    value = {
        "checkpoint": str(checkpoint),
        "global_step": step,
        "validation_energy": 1.0 / step,
        "psnr": 20.0 + step,
        "ssim": 0.8,
        "lpips": 0.2,
        "geometric_residual": 0.1,
        "finite_tensors": True,
        "complete_coverage": True,
        "asset_valid": True,
    }
    value.update(overrides)
    return value


def test_reference_only_promotions_are_atomic_and_asset_gated(tmp_path):
    manager = PromotionManager(tmp_path / "promotions")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    first = _validation(checkpoint, 1)
    promoted = manager.consider(first)
    assert "best_apex" in promoted
    assert manager.resolve("best_apex") == checkpoint
    assert not list((tmp_path / "promotions").glob("*.tmp"))

    invalid = _validation(checkpoint, 2, asset_valid=False, validation_energy=0.0)
    promoted = manager.consider(invalid)
    assert "best_apex" not in promoted
    assert manager.records["best_apex"]["global_step"] == 1


def test_async_queue_is_bounded_and_coalesces_stale_pending_requests(tmp_path):
    visited = []

    def worker(request):
        time.sleep(0.01)
        visited.append(request.step)
        return _validation(request.checkpoint, request.step)

    queue = ValidationQueue(worker, max_pending=2)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    queue.submit(ValidationRequest(1, 1, checkpoint))
    queue.submit(ValidationRequest(2, 2, checkpoint))
    queue.submit(ValidationRequest(3, 3, checkpoint))
    reports = queue.drain()
    queue.close()
    assert visited == [1, 3]
    assert [report["global_step"] for report in reports] == [1, 3]


def test_async_queue_snapshot_reconstructs_inflight_and_pending_work(tmp_path):
    gate = __import__("threading").Event()

    def worker(request):
        gate.wait(timeout=1)
        return _validation(request.checkpoint, request.step)

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    queue = ValidationQueue(worker, max_pending=2)
    queue.submit(ValidationRequest(4, 40, checkpoint))
    queue.submit(ValidationRequest(5, 50, checkpoint))
    snapshot = queue.snapshot_requests()
    assert [(item["generation"], item["step"]) for item in snapshot] == [(4, 40), (5, 50)]
    gate.set()
    queue.close()

    visited = []
    resumed = ValidationQueue(lambda request: visited.append(request.step) or _validation(checkpoint, request.step), max_pending=2)
    for item in snapshot:
        resumed.submit(ValidationRequest(item["generation"], item["step"], Path(item["checkpoint"])))
    resumed.drain()
    resumed.close()
    assert visited == [40, 50]


def test_early_stopping_validation_generation_is_idempotent():
    from second_jet_contact_measure.long_horizon.early_stopping import MultiMetricEarlyStopping

    stopper = MultiMetricEarlyStopping(min_steps=1, patience=1, min_relative_improvement=0.0)
    record = _validation("checkpoint", 1, generation=7)
    assert not stopper.observe(record, stationary_candidate=True)
    assert not stopper.observe(record, stationary_candidate=True)
    assert stopper.validations == 1
