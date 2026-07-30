import torch

from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)


def test_partition_and_padded_gradient_zeroing():
    value = torch.ones(4, requires_grad=True)
    mask = torch.tensor([True, True, False, False])
    item = OwnedParameter("global", value, OwnershipClass.REPLICATED_GLOBAL, mask)
    partition = ParameterPartition.classify([item])
    value.grad = torch.ones_like(value)
    partition.zero_padded_gradients()
    partition.assert_padded_gradients_zero()
    assert torch.equal(value.grad, torch.tensor([1.0, 1.0, 0.0, 0.0]))


def test_spatial_and_replicated_ownership_are_disjoint():
    left = OwnedParameter("left", torch.ones(1), OwnershipClass.REPLICATED_GLOBAL)
    right = OwnedParameter("right", torch.ones(1), OwnershipClass.SPATIAL_SHARD)
    partition = ParameterPartition.classify([left, right])
    assert partition.replicated == (left,)
    assert partition.spatial == (right,)
