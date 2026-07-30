import torch
from copy import deepcopy

from second_jet_contact_measure.checkpoint.reader import CheckpointReader
from second_jet_contact_measure.tests.protocol5_helpers import (
    committed_checkpoint,
    contract_hashes,
)


def test_optimizer_and_cursor_restore_exactly(tmp_path):
    checkpoint = committed_checkpoint(tmp_path)
    reader = CheckpointReader(
        checkpoint,
        expected_contract_hashes=contract_hashes(),
        expected_dataset_schema_hash="a" * 64,
    )
    optimizer = reader.optimizer_state()
    cursor = reader.data_cursor()
    assert optimizer["step"] == 1
    assert cursor["global_step"] == 1
    assert torch.equal(optimizer["first_moments"]["weight"], torch.zeros(2))
    assert torch.equal(optimizer["second_moments"]["weight"], torch.zeros(2))


def test_uninterrupted_and_resumed_adamw_sequence_match():
    from second_jet_contact_measure.training.adamw import AdamWConfig, DirectAdamW
    from second_jet_contact_measure.training.parameter_partition import (
        OwnedParameter,
        OwnershipClass,
        ParameterPartition,
    )

    configuration = AdamWConfig(learning_rate=0.01, weight_decay=0.02)

    def make_optimizer(value):
        parameter = value.detach().clone().requires_grad_(True)
        partition = ParameterPartition.classify(
            [OwnedParameter("weight", parameter, OwnershipClass.REPLICATED_GLOBAL)]
        )
        return parameter, DirectAdamW(partition, configuration)

    initial = torch.tensor([0.25, -0.5], dtype=torch.float32)
    uninterrupted_parameter, uninterrupted = make_optimizer(initial)
    uninterrupted_parameter.grad = torch.tensor([0.1, -0.2])
    uninterrupted.commit(uninterrupted.propose())
    saved_parameter = uninterrupted_parameter.detach().clone()
    saved_optimizer = deepcopy(uninterrupted.state_dict())
    uninterrupted_parameter.grad = torch.tensor([-0.3, 0.4])
    uninterrupted.commit(uninterrupted.propose())

    resumed_parameter, resumed = make_optimizer(saved_parameter)
    resumed.load_state_dict(saved_optimizer)
    resumed_parameter.grad = torch.tensor([-0.3, 0.4])
    resumed.commit(resumed.propose())

    assert torch.equal(resumed_parameter, uninterrupted_parameter)
    assert resumed.step_number == uninterrupted.step_number
    assert torch.equal(
        resumed.first_moments["weight"],
        uninterrupted.first_moments["weight"],
    )
    assert torch.equal(
        resumed.second_moments["weight"],
        uninterrupted.second_moments["weight"],
    )
