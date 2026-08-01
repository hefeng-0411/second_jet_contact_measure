from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from second_jet_contact_measure.capacity.oom_recovery import (
    reduce_after_oom,
    restore_numerical_state,
    snapshot_numerical_state,
)
from second_jet_contact_measure.capacity.saturation_search import CapacityProfile
from second_jet_contact_measure.ema.lie_group import ema_se3, ema_so3, se3_exp, so3_exp
from second_jet_contact_measure.ema.state import EMAState
from second_jet_contact_measure.evaluation.volumetric import volumetric_render
from second_jet_contact_measure.errors import ImplicitSolverError
from second_jet_contact_measure.long_horizon.attempt_consensus import (
    StepFailureKind,
    agree_step_attempt,
    classify_step_exception,
)
from second_jet_contact_measure.long_horizon.checkpoint import (
    load_long_checkpoint,
    write_long_checkpoint,
)
from second_jet_contact_measure.long_horizon.config import LongHorizonConfig
from second_jet_contact_measure.long_horizon.convergence import ConvergenceTracker
from second_jet_contact_measure.long_horizon.early_stopping import MultiMetricEarlyStopping
from second_jet_contact_measure.long_horizon.global_stream import GlobalUIDStream
from second_jet_contact_measure.long_horizon.run_state import RunMetadata
from second_jet_contact_measure.long_horizon.trainer import _hardware_matches_family
from second_jet_contact_measure.optimization.adaptive_timestep import AdaptiveTimestepController
from second_jet_contact_measure.runtime.protocol5_engine import Protocol5Engine
from second_jet_contact_measure.scheduling.scheduler import LongHorizonScheduler
from second_jet_contact_measure.training.adamw import AdamWConfig, DirectAdamW
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)
from second_jet_contact_measure.training.solver_consensus import require_global_solver_success


def _optimizer(parameter: torch.Tensor) -> DirectAdamW:
    partition = ParameterPartition.classify(
        [OwnedParameter("weight", parameter, OwnershipClass.REPLICATED_GLOBAL)]
    )
    return DirectAdamW(partition, AdamWConfig(learning_rate=2.0e-3, weight_decay=1.0e-2))


def _scheduler() -> LongHorizonScheduler:
    return LongHorizonScheduler(2.0e-3, 1.0e-5, 5, 13, 2.0, 0.9, 0.5, 0.9)


def test_modes_separate_smoke_from_production_horizons():
    smoke = dict(world_size=1, spatial_size=1, view_size=1, device_family="a6000")
    production = dict(world_size=2, spatial_size=2, view_size=1, device_family="a6000")
    LongHorizonConfig(mode="smoke_test", max_steps=2, **smoke).validate()
    LongHorizonConfig(mode="finite_horizon", max_steps=1000, **production).validate()
    LongHorizonConfig(mode="unbounded_horizon", max_steps=-1, **production).validate()
    with pytest.raises(ValueError):
        LongHorizonConfig(mode="finite_horizon", max_steps=999, **production).validate()
    with pytest.raises(ValueError):
        LongHorizonConfig(
            mode="finite_horizon",
            max_steps=1000,
            minimum_time_step=0.03,
            **production,
        ).validate()


def test_gpu_profile_names_prevent_a6000_launcher_on_a100():
    assert _hardware_matches_family("NVIDIA RTX A6000", (8, 6), "a6000")
    assert _hardware_matches_family("NVIDIA A100-SXM4-80GB", (8, 0), "a100")
    assert _hardware_matches_family("NVIDIA A800 80GB PCIe", (8, 0), "a100")
    assert not _hardware_matches_family("NVIDIA A100-SXM4-80GB", (8, 0), "a6000")


def test_solver_outcome_classification_and_adaptive_state_roundtrip():
    result = SimpleNamespace(converged=True, residual_norm=5.0e-8)
    assert require_global_solver_success(
        result, None, phase="forward", device="cpu"
    ) is result
    with pytest.raises(ImplicitSolverError, match="residual=1.5e-06"):
        require_global_solver_success(
            SimpleNamespace(converged=False, residual_norm=1.5e-6),
            None,
            phase="forward",
            device="cpu",
        )

    engine = object.__new__(Protocol5Engine)
    engine.timestep_controller = AdaptiveTimestepController(0.001, 0.02)
    engine.current_time_step = 0.02
    engine.last_accepted_time_step = 0.02
    engine.total_solver_rejections = 0
    engine.last_timestep_decision = "initial"
    retry = engine.reject_implicit_step()
    assert retry["retry_time_step"] == 0.01
    forward = SimpleNamespace(
        path_energies=(torch.tensor(1.0), torch.tensor(0.99)),
        solves=(
            SimpleNamespace(
                converged=True,
                residual_norm=1.0e-8,
                iterations=1,
                dissipation=1.0,
            ),
        ),
    )
    decision = engine.accept_implicit_step(forward)
    assert decision["accepted_time_step"] == 0.01
    assert decision["next_time_step"] == 0.0125
    saved = engine.solver_control_state_dict()
    restored = object.__new__(Protocol5Engine)
    restored.timestep_controller = AdaptiveTimestepController(0.001, 0.02)
    restored.load_solver_control_state_dict(saved)
    assert restored.solver_control_state_dict() == saved


def test_complete_step_failure_consensus_preserves_retry_class_and_diagnostics():
    numerical = classify_step_exception(
        FloatingPointError("synchronized gradients contain nonfinite values"),
        rank=3,
    )
    assert StepFailureKind(numerical.kind) is StepFailureKind.NUMERICAL
    assert numerical.rank == 3
    assert "nonfinite" in numerical.message
    oom = classify_step_exception(RuntimeError("CUDA out of memory"), rank=2)
    assert StepFailureKind(oom.kind) is StepFailureKind.OUT_OF_MEMORY
    fatal = classify_step_exception(RuntimeError("NCCL communicator aborted"), rank=1)
    assert StepFailureKind(fatal.kind) is StepFailureKind.FATAL

    outcome = agree_step_attempt(
        ImplicitSolverError("adjoint", 2.5e-6),
        device="cpu",
        rank=2,
    )
    assert outcome.kind is StepFailureKind.NUMERICAL
    assert outcome.failures[0].rank == 2
    assert outcome.failures[0].phase == "adjoint"
    assert outcome.failures[0].residual == 2.5e-6


def test_global_stream_visits_every_uid_once_before_reshuffle_and_resumes():
    uids = tuple(f"uid-{index:02d}" for index in range(11))
    stream = GlobalUIDStream(uids, batch_size=4, global_seed=91)
    seen = []
    descriptors = []
    while stream.cursor < len(uids):
        descriptor = stream.peek()
        descriptors.append(descriptor)
        seen.extend(descriptor.uids)
        stream.commit(descriptor)
    assert len(seen) == len(set(seen)) == len(uids)
    assert set(seen) == set(uids)
    assert [len(value.uids) for value in descriptors] == [4, 4, 3]

    resumed = GlobalUIDStream(uids, batch_size=4, global_seed=91)
    resumed.load_state_dict(stream.state_dict())
    assert resumed.peek().uids == stream.peek().uids
    assert resumed.peek().conditioning_view_indices.shape == (4, 24)


def test_minimal_run_metadata_contains_only_continuation_fields(tmp_path):
    metadata = RunMetadata("unit", global_step=7, dataset_cursor=19, ema_updates=7)
    path = tmp_path / "run_state.json"
    metadata.write(path)
    decoded = json.loads(path.read_text())
    assert set(decoded) == set(asdict(metadata))
    assert RunMetadata.read(path) == metadata
    assert not path.with_name("run_state.json.tmp").exists()


def test_scheduler_and_ema_advance_only_after_commit():
    parameter = torch.tensor([1.0, -2.0], requires_grad=True)
    ema = EMAState({"weight": parameter}, maximum_decay=0.99)
    scheduler = _scheduler()
    initial_rate = scheduler.rate()
    assert ema.update({"weight": parameter}, committed=False) == ema.decay()
    assert ema.updates == scheduler.step_number == 0
    before = {"weight": parameter.detach().clone()}
    parameter.data.add_(0.1)
    after = {"weight": parameter.detach().clone()}
    gradients = {"weight": torch.ones_like(parameter)}
    ema.update({"weight": parameter}, committed=True)
    scheduler.advance_after_commit(
        parameter_before=before,
        parameter_after=after,
        gradient_before=gradients,
        gradient_after={"weight": 2 * gradients["weight"]},
    )
    assert ema.updates == scheduler.step_number == 1
    assert scheduler.rate() > initial_rate


def test_lie_group_ema_stays_on_so3_and_se3():
    shadow_rotation = torch.eye(3)
    live_rotation = so3_exp(torch.tensor([0.2, -0.1, 0.05]))
    averaged_rotation = ema_so3(shadow_rotation, live_rotation, 0.8)
    assert torch.allclose(averaged_rotation.T @ averaged_rotation, torch.eye(3), atol=1.0e-6)
    assert torch.linalg.det(averaged_rotation) > 0

    shadow_transform = torch.eye(4)
    live_transform = se3_exp(torch.tensor([0.4, -0.2, 0.1, 0.2, 0.0, -0.1]))
    averaged_transform = ema_se3(shadow_transform, live_transform, 0.75)
    assert torch.allclose(averaged_transform[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    assert torch.allclose(
        averaged_transform[:3, :3].T @ averaged_transform[:3, :3],
        torch.eye(3),
        atol=1.0e-6,
    )


def test_oom_snapshot_is_deep_and_workload_only():
    parameter = torch.tensor([0.5, -0.5], requires_grad=True)
    optimizer = _optimizer(parameter)
    ema = EMAState({"weight": parameter})
    scheduler = _scheduler()
    snapshot = snapshot_numerical_state(
        {"weight": parameter}, optimizer, ema, scheduler, cursor=12
    )
    parameter.grad = torch.tensor([1.0, -1.0])
    optimizer.commit(optimizer.propose())
    ema.update({"weight": parameter}, committed=True)
    scheduler.step_number = 4
    restored_cursor = restore_numerical_state(
        snapshot, {"weight": parameter}, optimizer, ema, scheduler
    )
    assert restored_cursor == 12
    assert torch.equal(parameter, torch.tensor([0.5, -0.5]))
    assert optimizer.step_number == ema.updates == scheduler.step_number == 0

    profile = CapacityProfile(8, 16, 4096, 3, 2, 256)
    reduced = reduce_after_oom(profile)
    assert reduced.contact_chunk == 2048
    assert reduced.object_batch == profile.object_batch


def test_early_stopping_requires_complete_finite_asset_and_stationarity():
    stopper = MultiMetricEarlyStopping(min_steps=10, patience=2, min_relative_improvement=0.01)

    def record(step, energy=1.0, *, asset=True, complete=True):
        return {
            "global_step": step,
            "validation_energy": energy,
            "lpips": 0.2,
            "psnr": 20.0,
            "ssim": 0.8,
            "geometric_residual": 0.1,
            "asset_valid": asset,
            "complete_coverage": complete,
            "finite_tensors": True,
        }

    assert not stopper.observe(record(10, asset=False), stationary_candidate=True)
    assert stopper.validations == 0
    assert not stopper.observe(record(10), stationary_candidate=True)
    assert not stopper.observe(record(11, 1.001), stationary_candidate=True)
    assert stopper.observe(record(12, 1.002), stationary_candidate=True)


def test_convergence_state_roundtrip_preserves_future_stop_decisions():
    tracker = ConvergenceTracker(3, 1.0, 1.0, 1.0)
    tracker.update(1.0, 0.2, 0.1)
    tracker.update(0.9, 0.1, 0.05)
    restored = ConvergenceTracker(3, 1.0, 1.0, 1.0)
    restored.load_state_dict(tracker.state_dict())
    assert restored.state_dict() == tracker.state_dict()
    assert restored.update(0.8, 0.05, 0.02) == tracker.update(0.8, 0.05, 0.02)


def test_volumetric_renderer_has_exact_alpha_compositing_and_gradients():
    density = torch.zeros(2, requires_grad=True)
    color = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    depths = torch.tensor([0.25, 0.75])
    intervals = torch.ones(2)
    result = volumetric_render(density, color, depths, intervals)
    alpha = 1 - torch.exp(-torch.nn.functional.softplus(torch.tensor(0.0)))
    expected = torch.tensor([alpha, (1 - alpha) * alpha])
    assert torch.allclose(result.weights, expected)
    result.color.sum().backward()
    assert density.grad is not None and torch.isfinite(density.grad).all()


def test_cuda_optimizer_ema_scheduler_memory_is_stable_for_1000_commits():
    device = torch.device("cuda:0")
    parameter = torch.linspace(-0.2, 0.3, 1024, device=device).requires_grad_(True)
    optimizer = _optimizer(parameter)
    scheduler = _scheduler()
    ema = EMAState({"weight": parameter})
    gradient = torch.empty_like(parameter)
    first = 0
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1000):
        gradient.copy_(torch.sin(parameter.detach() + (step + 1) * 0.001))
        parameter.grad = gradient
        before = {"weight": parameter.detach().clone()}
        optimizer.commit(optimizer.propose(learning_rate=scheduler.rate()))
        after = {"weight": parameter.detach().clone()}
        scheduler.advance_after_commit(
            parameter_before=before,
            parameter_after=after,
            gradient_before={"weight": gradient},
            gradient_after={"weight": gradient},
        )
        ema.update({"weight": parameter}, committed=True)
        if step == 19:
            torch.cuda.synchronize(device)
            first = torch.cuda.memory_allocated(device)
    torch.cuda.synchronize(device)
    final = torch.cuda.memory_allocated(device)
    assert final - first < 1024 * 1024
    assert optimizer.step_number == scheduler.step_number == ema.updates == 1000


@pytest.mark.parametrize("steps", [10, 100, 1000])
def test_exact_long_horizon_checkpoint_resume_at_required_endurance_lengths(tmp_path, steps):
    uids = tuple(f"u{index}" for index in range(9))

    def initialize():
        parameter = torch.linspace(-0.2, 0.3, 16).requires_grad_(True)
        optimizer = _optimizer(parameter)
        scheduler = _scheduler()
        ema = EMAState({"weight": parameter}, maximum_decay=0.999, power=0.75)
        stream = GlobalUIDStream(uids, batch_size=4, global_seed=17)
        return parameter, optimizer, scheduler, ema, stream

    def advance(state, stop):
        parameter, optimizer, scheduler, ema, stream = state
        while optimizer.step_number < stop:
            descriptor = stream.peek()
            phase = optimizer.step_number + 1
            parameter.grad = torch.sin(parameter.detach() + phase * 0.013)
            before = {"weight": parameter.detach().clone()}
            gradient = {"weight": parameter.grad.detach().clone()}
            optimizer.commit(optimizer.propose(learning_rate=scheduler.rate()))
            after = {"weight": parameter.detach().clone()}
            scheduler.advance_after_commit(
                parameter_before=before,
                parameter_after=after,
                gradient_before=gradient,
                gradient_after=gradient,
            )
            ema.update({"weight": parameter}, committed=True)
            stream.commit(descriptor)
        return state

    uninterrupted = advance(initialize(), steps)
    split = max(1, steps // 2)
    partial = advance(initialize(), split)
    parameter, optimizer, scheduler, ema, stream = partial
    # Simulate a rank discovering OOM after local mutable work. The failed
    # attempt is rolled back before the checkpoint/resume boundary.
    oom_snapshot = snapshot_numerical_state(
        {"weight": parameter}, optimizer, ema, scheduler, stream.cursor
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.commit(optimizer.propose(learning_rate=scheduler.rate()))
    ema.update({"weight": parameter}, committed=True)
    restored_cursor = restore_numerical_state(
        oom_snapshot, {"weight": parameter}, optimizer, ema, scheduler
    )
    assert restored_cursor == stream.cursor
    payload = {
        "parameters": {"weight": parameter},
        "optimizer": optimizer.state_dict(),
        "ema": ema.state_dict(),
        "scheduler": scheduler.state_dict(),
        "stream": stream.state_dict(),
        "capacity": asdict(CapacityProfile(4, 2, 256, 1, 1, 128)),
        "capacity_calibration": {
            "calibrated": False,
            "trials": [],
            "memory_history": [],
        },
        "convergence": ConvergenceTracker(3, 1.0, 1.0, 1.0).state_dict(),
        "validation_generation": 0,
        "validation_requests": [],
        "terminal": {"value": parameter.detach()},
        "tensor_ring": {"ranks": [2, 2, 2]},
        "ray_quadrature": {"conditioning_views": 24},
        "spatial_lattice": {"shape": [4, 4, 4]},
        "config": {"test": True},
    }
    checkpoint = write_long_checkpoint(tmp_path / f"run-{steps}", step=split, payload=payload)
    loaded = load_long_checkpoint(checkpoint)

    resumed_parameter = loaded["parameters"]["weight"].detach().requires_grad_(True)
    resumed_optimizer = _optimizer(resumed_parameter)
    resumed_optimizer.load_state_dict(loaded["optimizer"])
    resumed_scheduler = _scheduler()
    resumed_scheduler.load_state_dict(loaded["scheduler"])
    resumed_ema = EMAState({"weight": resumed_parameter}, maximum_decay=0.999, power=0.75)
    resumed_ema.load_state_dict(loaded["ema"], {"weight": resumed_parameter})
    resumed_stream = GlobalUIDStream(uids, batch_size=4, global_seed=17)
    resumed_stream.load_state_dict(loaded["stream"])
    resumed = advance(
        (resumed_parameter, resumed_optimizer, resumed_scheduler, resumed_ema, resumed_stream),
        steps,
    )

    assert torch.equal(resumed[0], uninterrupted[0])
    assert torch.equal(resumed[3].shadow["weight"], uninterrupted[3].shadow["weight"])
    assert resumed[1].step_number == resumed[2].step_number == resumed[3].updates == steps
    assert resumed[4].state_dict() == uninterrupted[4].state_dict()
