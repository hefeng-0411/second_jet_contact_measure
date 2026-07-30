import torch

from second_jet_contact_measure.training.gradient_norm import (
    clip_gradients,
    global_gradient_norm,
)
from second_jet_contact_measure.training.parameter_partition import (
    OwnedParameter,
    OwnershipClass,
    ParameterPartition,
)


def test_unique_global_norm_and_clip_factor():
    parameter = torch.tensor([3.0, 4.0], requires_grad=True)
    parameter.grad = torch.tensor([3.0, 4.0])
    partition = ParameterPartition.classify(
        [OwnedParameter("p", parameter, OwnershipClass.REPLICATED_GLOBAL)]
    )
    norm = global_gradient_norm(partition, world_rank=0, g_v=0)
    factor = clip_gradients(partition, norm, threshold=2.5)
    assert torch.allclose(norm, torch.tensor(5.0))
    assert torch.allclose(factor, torch.tensor(0.5))
    assert torch.allclose(parameter.grad, torch.tensor([1.5, 2.0]))
