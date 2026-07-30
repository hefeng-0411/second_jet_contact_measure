import torch

from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.sparse_archives import load_feature_archives
from second_jet_contact_measure.energy.total import (
    EnergyContext,
    EnergyWeights,
    TotalEnergy,
)
from second_jet_contact_measure.metriplectic.operator import MetriplecticOperator
from second_jet_contact_measure.solver.implicit_step import implicit_step
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.solver.structured_state import StructuredState
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout


def test_one_uid_protocol1_to_protocol2_to_protocol3(representative):
    archive = load_feature_archives([representative.features])
    box = parse_bounding_box(representative.bounding_box)
    source = archive.values[:128, :8].float()
    feature = source.mean(dim=0)
    layout = TensorRingLayout(1, (4, 4, 4), 3, 3, 3, (2, 2, 2))
    moments = (
        feature[None, None].expand(1, 64, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
        feature[None, None].expand(1, 3, 8).contiguous(),
    )
    parameters = make_initialization_parameters(layout, 8, seed=303, scale=0.02)
    protocol2 = initialize_tensor_ring(layout, *moments, parameters)
    state = StructuredState.from_tensor_ring(protocol2)
    energy = TotalEnergy(
        EnergyWeights(
            observation=0,
            gauss_codazzi=1.0e-3,
            metric=1.0e-3,
            curvature=1.0e-3,
            appearance=1.0e-3,
            feature_anchor=0,
            structure_anchor=0,
            hamiltonian=1.0e-3,
        )
    )
    result = implicit_step(
        state,
        0.02,
        energy,
        MetriplecticOperator(),
        context=EnergyContext(pullback_metric=box.metric[None]),
        options=NewtonOptions(tolerance=1.0e-6, max_iterations=6),
    )
    assert archive.validity_mask[0]
    assert result.converged
    assert result.energy_after <= result.energy_before + 1.0e-6
    result.state.validate()
