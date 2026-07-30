import torch

from second_jet_contact_measure.training.adamw import DirectAdamW
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)
from second_jet_contact_measure.training.step_commit import commit_if_globally_valid


def test_failed_proposal_does_not_mutate_state():
    value = torch.tensor([1.0], requires_grad=True)
    value.grad = torch.tensor([1.0])
    partition = ParameterPartition.classify(
        [OwnedParameter("p", value, OwnershipClass.REPLICATED_GLOBAL)]
    )
    optimizer = DirectAdamW(partition)
    proposal = optimizer.propose()
    committed = commit_if_globally_valid(
        optimizer,
        proposal,
        local_valid=False,
        device="cpu",
    )
    assert not committed
    assert optimizer.step_number == 0
    assert value.item() == 1
