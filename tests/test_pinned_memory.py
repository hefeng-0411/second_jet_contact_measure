import torch

from second_jet_contact_measure.data.pinned_batch import empty_pinned
from second_jet_contact_measure.errors import PinnedMemoryError


def test_pinned_allocator_is_explicitly_verified():
    try:
        tensor = empty_pinned((2, 4, 8, 8), torch.uint8, channels_last=True)
    except PinnedMemoryError as error:
        assert "pin-memory allocator" in str(error)
    else:
        assert tensor.is_pinned()
        assert tensor.is_contiguous(memory_format=torch.channels_last)
