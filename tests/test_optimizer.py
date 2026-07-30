import torch

from second_jet_contact_measure.training.adamw import AdamWConfig, DirectAdamW
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)


def test_adamw_first_step_matches_equation():
    value = torch.tensor([1.0], requires_grad=True)
    value.grad = torch.tensor([2.0])
    partition = ParameterPartition.classify(
        [OwnedParameter("p", value, OwnershipClass.REPLICATED_GLOBAL)]
    )
    optimizer = DirectAdamW(
        partition,
        AdamWConfig(
            learning_rate=0.1,
            beta1=0.9,
            beta2=0.999,
            epsilon=1.0e-8,
            weight_decay=0.01,
        ),
    )
    proposal = optimizer.propose()
    assert torch.allclose(proposal.parameters["p"], torch.tensor([0.899]), atol=1.0e-6)
    optimizer.commit(proposal)
    assert optimizer.step_number == 1
