import torch

from second_jet_contact_measure.training.objective import ObjectiveConfig, assemble_objective


def test_objective_equation_and_unique_ownership():
    value = assemble_objective(
        torch.tensor(8.0),
        [torch.tensor(4.0)],
        [torch.tensor(2.0)],
        [torch.tensor(0.5)],
        [torch.tensor(0.25)],
        valid_energy_count=torch.tensor(4.0),
        valid_state_count=torch.tensor(2.0),
        config=ObjectiveConfig(
            path_weight=2,
            residual_weight=3,
            chain_weight=4,
            skew_weight=5,
            path_weights=(1.0,),
        ),
    )
    expected = 2 + 2 * 1 + 3 * 1 + 4 * 0.25 + 5 * 0.0625
    assert torch.allclose(value.total, torch.tensor(expected))
    zero = assemble_objective(
        torch.tensor(8.0),
        [torch.tensor(4.0)],
        [torch.tensor(2.0)],
        [torch.tensor(0.5)],
        [torch.tensor(0.25)],
        valid_energy_count=torch.tensor(4.0),
        valid_state_count=torch.tensor(2.0),
        config=ObjectiveConfig(path_weights=(1.0,)),
        owns_observation=False,
        owns_spatial=False,
        owns_global=False,
    )
    assert zero.total == 0
