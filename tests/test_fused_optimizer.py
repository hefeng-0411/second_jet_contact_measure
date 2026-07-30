import torch

from second_jet_contact_measure.optimization.fused_optimizer import (
    foreach_adamw_proposal,
)
from second_jet_contact_measure.training.adamw import AdamWConfig, DirectAdamW
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)


def test_foreach_optimizer_matches_fp32_reference_proposal():
    values = [
        torch.tensor([1.0, -2.0], requires_grad=True),
        torch.tensor([0.5], requires_grad=True),
    ]
    values[0].grad = torch.tensor([0.2, -0.3])
    values[1].grad = torch.tensor([0.4])
    partition = ParameterPartition.classify(
        [
            OwnedParameter(
                f"p{index}",
                value,
                OwnershipClass.REPLICATED_GLOBAL,
            )
            for index, value in enumerate(values)
        ]
    )
    config = AdamWConfig()
    reference = DirectAdamW(partition, config)
    expected = reference.propose()
    observed = foreach_adamw_proposal(
        partition,
        reference.first_moments,
        reference.second_moments,
        step=1,
        config=config,
    )
    for name in expected.parameters:
        assert torch.allclose(
            expected.parameters[name],
            observed.parameters[name],
            rtol=1.0e-6,
            atol=1.0e-7,
        )
