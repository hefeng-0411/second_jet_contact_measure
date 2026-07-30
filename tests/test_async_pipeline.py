import time

import torch

from second_jet_contact_measure.runtime.async_pipeline import (
    DeterministicAsyncPipeline,
    SlotState,
)


def test_async_pipeline_preserves_manifest_order_and_bounds():
    def read(value):
        time.sleep(0.001 * (3 - value % 3))
        return value

    pipeline = DeterministicAsyncPipeline(
        prefetch_slots=3,
        io_workers=3,
        read=read,
        decode=lambda value: value + 1,
        canonicalize=lambda value: value * 2,
        pin=lambda value: torch.tensor(value),
        transfer=lambda value, device, stream: value.to(device),
        device="cpu",
    )
    outputs = [int(value) for _, value in pipeline.map(range(8))]
    assert outputs == [2 * (value + 1) for value in range(8)]
    assert all(slot.state is SlotState.EMPTY for slot in pipeline.slots)
    assert pipeline.last_measurement is not None
    assert pipeline.last_measurement.item_count == 8
    assert 0 <= pipeline.last_measurement.overlap_ratio <= 1
