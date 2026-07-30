import torch

from second_jet_contact_measure.training.gradient_sync import synchronize_gradients
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)


def test_local_gradient_sync_preserves_valid_and_zeros_padding():
    parameter = torch.ones(4, requires_grad=True)
    parameter.grad = torch.tensor([2.0, 3.0, 4.0, 5.0])
    partition = ParameterPartition.classify(
        [
            OwnedParameter(
                "p",
                parameter,
                OwnershipClass.REPLICATED_GLOBAL,
                torch.tensor([True, True, False, False]),
            )
        ]
    )
    synchronize_gradients(partition, view_group=None)
    assert torch.equal(parameter.grad, torch.tensor([2.0, 3.0, 0.0, 0.0]))
