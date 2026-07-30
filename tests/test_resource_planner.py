import torch

from second_jet_contact_measure.config.protocol5 import Protocol5Config
from second_jet_contact_measure.runtime.resource_planner import plan_resources


def configuration(auto_tune_memory=True):
    return Protocol5Config(
        world_size=2,
        spatial_size=2,
        view_size=1,
        device_family="a6000",
        auto_tune_memory=auto_tune_memory,
        memory_reserve_gib=1,
        max_batch_size=32,
        max_view_microbatch=64,
        max_extraction_spatial_tile=1024,
    )


def test_resource_plan_scales_only_independent_work_dimensions(monkeypatch):
    monkeypatch.setattr(
        "second_jet_contact_measure.runtime.resource_planner._collective_minimum",
        lambda value, device: value,
    )
    tuned, plan = plan_resources(
        configuration(),
        torch.device("cpu"),
        free_bytes=16 * 1024**3,
        total_bytes=48 * 1024**3,
    )
    assert tuned.batch_size == 32
    assert tuned.view_microbatch == 64
    assert tuned.extraction_spatial_tile == 1024
    assert tuned.allow_tf32 is False
    assert plan.usable_bytes < plan.minimum_free_bytes


def test_disabled_resource_plan_preserves_configured_sizes(monkeypatch):
    monkeypatch.setattr(
        "second_jet_contact_measure.runtime.resource_planner._collective_minimum",
        lambda value, device: value,
    )
    tuned, plan = plan_resources(
        configuration(False),
        torch.device("cpu"),
        free_bytes=16 * 1024**3,
        total_bytes=48 * 1024**3,
    )
    assert tuned.batch_size == 1
    assert tuned.view_microbatch == 8
    assert tuned.extraction_spatial_tile == 64
    assert plan.enabled is False
