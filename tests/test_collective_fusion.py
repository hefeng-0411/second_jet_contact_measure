import torch

from second_jet_contact_measure.optimization.collective_fusion import (
    pack_collective,
    unpack_collective,
)


def test_collective_pack_unpack_is_exact_and_ordered():
    tensors = [
        torch.arange(6, dtype=torch.float64).reshape(2, 3),
        torch.tensor([7.0, 8.0], dtype=torch.float64),
    ]
    packed = pack_collective(tensors)
    restored = unpack_collective(packed)
    assert packed.offsets == (0, 6, 8)
    assert all(torch.equal(left, right) for left, right in zip(tensors, restored))
