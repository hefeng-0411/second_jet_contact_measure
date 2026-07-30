import pytest
import torch

from second_jet_contact_measure.data.image_bank import (
    _numeric_pngs,
    decode_full_image_bank,
    scan_image_validity_mask,
)
from second_jet_contact_measure.errors import PinnedMemoryError


def test_exact_numeric_frame_order(representative):
    indexed = _numeric_pngs(representative.renders)
    assert [index for index, _ in indexed] == list(range(150))
    assert [path.name for _, path in indexed[:3]] == ["000.png", "001.png", "002.png"]


def test_missing_physical_frame_slots_are_reported(manifest):
    incomplete = next(
        entry for entry in manifest.entries if len(list(entry.renders.glob("*.png"))) != 150
    )
    validity = scan_image_validity_mask(incomplete.renders, 150, (512, 512))
    present = {int(path.stem) for path in incomplete.renders.glob("*.png")}
    missing = sorted(set(range(150)) - present)
    assert missing
    assert not validity[missing].any()
    try:
        bank = decode_full_image_bank(incomplete.renders)
    except PinnedMemoryError:
        pytest.skip("restricted runner has no CUDA-backed pinned allocator")
    assert not bank.validity_mask[missing].any()
    assert torch.count_nonzero(bank.tensor[missing]) == 0
