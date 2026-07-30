import torch

from second_jet_contact_measure.energy.total import EnergyContext, EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import MetriplecticOperator
from second_jet_contact_measure.runtime.protocol5_engine import (
    initialize_physical_batch,
    initialize_physical_uid,
)
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.training.forward_pipeline import execute_forward_pipeline
from second_jet_contact_measure.training.batch_energy import BatchAdditiveEnergy


def test_physical_p1_p2_p3_reference_forward(representative):
    initialization = initialize_physical_uid(
        representative.uid,
        lattice_shape=(4, 4, 4),
        device="cpu",
        global_seed=17,
    )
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
    result = execute_forward_pipeline(
        lambda: initialization,
        lambda value: value.state,
        energy=energy,
        operator=MetriplecticOperator(),
        energy_context=EnergyContext(pullback_metric=initialization.box_metric),
        time_steps=[0.02],
        options=NewtonOptions(tolerance=1.0e-6, max_iterations=6),
    )
    assert result.solves[0].converged
    assert result.solves[0].energy_after <= result.solves[0].energy_before + 1.0e-6
    assert result.residual_squared_norms[0] >= 0
    assert all(torch.isfinite(core).all() for core in result.terminal_state.cores)


def test_physical_batch_changes_real_tensor_ring_batch(manifest):
    selected = tuple(entry.uid for entry in manifest.entries[:2])
    initialization = initialize_physical_batch(
        selected,
        lattice_shape=(4, 4, 4),
        device="cpu",
        global_seed=17,
    )
    assert initialization.uids == selected
    assert initialization.state.layout.batch_size == 2
    assert initialization.state.gx.shape[0] == 2
    assert initialization.box_metric.shape == (2, 3, 3)
    assert initialization.validity_mask.shape == (2,)


def test_batch_energy_is_additive_for_duplicated_objects(representative):
    single = initialize_physical_batch(
        (representative.uid,),
        lattice_shape=(4, 4, 4),
        device="cpu",
        global_seed=17,
    )
    duplicated = initialize_physical_batch(
        (representative.uid, representative.uid),
        lattice_shape=(4, 4, 4),
        device="cpu",
        global_seed=17,
    )
    energy = BatchAdditiveEnergy(TotalEnergy())
    single_value = energy(
        single.state,
        EnergyContext(pullback_metric=single.box_metric),
    )
    duplicated_value = energy(
        duplicated.state,
        EnergyContext(pullback_metric=duplicated.box_metric),
    )
    assert torch.allclose(duplicated_value, 2 * single_value, rtol=1.0e-6)
