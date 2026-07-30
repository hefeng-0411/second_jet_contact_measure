import torch

from second_jet_contact_measure.basis.bspline import cubic_bspline_support
from second_jet_contact_measure.tensor_ring.contraction import (
    RingBasisInputs,
    _contract_raw_cores,
    contract_log_density,
)
from second_jet_contact_measure.tensor_ring.initialization import (
    initialize_tensor_ring,
    make_initialization_parameters,
)
from second_jet_contact_measure.tensor_ring.jacobians import (
    RingCoreTangents,
    ring_jvp,
    ring_vjp,
)
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout
from second_jet_contact_measure.tensor_ring.state import TensorRingState


def _fixture():
    generator = torch.Generator().manual_seed(21)
    layout = TensorRingLayout(2, (4, 4, 4), 4, 3, 4, (5, 7, 3))
    feature_dimension = 8
    moments = (
        torch.randn((2, 64, feature_dimension), generator=generator),
        torch.randn((2, 4, feature_dimension), generator=generator),
        torch.randn((2, 3, feature_dimension), generator=generator),
        torch.randn((2, 4, feature_dimension), generator=generator),
    )
    parameters = make_initialization_parameters(
        layout, feature_dimension, seed=12, scale=0.3
    )
    state = initialize_tensor_ring(layout, *moments, parameters)
    points = torch.tensor(
        [[-0.3, 0.2, 0.6], [0.7, -0.4, 0.1], [0.0, 0.0, 0.0]]
    )
    inputs = RingBasisInputs(
        torch.tensor([0, 1, 0], dtype=torch.int64),
        cubic_bspline_support(points, layout.lattice_shape, storage_dtype=torch.float32),
        torch.randn((3, 4), generator=generator),
        torch.randn((3, 3), generator=generator),
        torch.randn((3, 4), generator=generator),
    )
    return generator, layout, state, moments, parameters, inputs


def test_explicit_small_dense_contraction_parity():
    _, layout, state, _, _, inputs = _fixture()
    r1, r2, r3 = layout.ranks
    gx = state.gx_master.reshape(2, 64, -1)[..., :r1]
    gn = state.gn_master[:, :, :r1, :r2]
    gb = state.gb_master[:, :, :r2, :r3]
    ga = state.ga_master[:, :, :r3]
    dense_coefficient = torch.einsum(
        "bix,bjxy,bkyz,blz->bijkl", gx, gn, gb, ga
    )
    spatial_basis = torch.zeros((3, 64))
    spatial_basis.scatter_add_(
        1, inputs.spatial.indices.to(torch.int64), inputs.spatial.values.float()
    )
    dense = torch.einsum(
        "qijkl,qi,qj,qk,ql->q",
        dense_coefficient.index_select(0, inputs.batch_indices),
        spatial_basis,
        inputs.normal,
        inputs.curvature,
        inputs.appearance,
    )
    ring = contract_log_density(state, inputs).log_density
    relative = 2.0 * torch.linalg.vector_norm(ring - dense) / (
        1.0 + torch.linalg.vector_norm(dense)
    )
    assert float(relative) < 1.0e-5


def test_each_core_jvp_and_vjp():
    generator, layout, state, _, _, inputs = _fixture()
    shapes = layout.core_shapes
    zeros = {
        name: torch.zeros(shape)
        for name, shape in shapes.items()
    }
    tangent_values = {
        name: torch.randn(shape, generator=generator) * layout.padded_masks()[name]
        for name, shape in shapes.items()
    }
    cotangent = torch.tensor([0.4, -0.7, 0.2])
    vjp = ring_vjp(state, inputs, cotangent)
    for core_name, field_name in (
        ("Gx", "gx"),
        ("Gn", "gn"),
        ("GB", "gb"),
        ("Ga", "ga"),
    ):
        local = dict(zeros)
        local[core_name] = tangent_values[core_name]
        tangents = RingCoreTangents(
            local["Gx"], local["Gn"], local["GB"], local["Ga"]
        )
        analytical = ring_jvp(state, inputs, tangents)
        step = 2.0e-4
        master = list(state.master_cores)
        index = {"Gx": 0, "Gn": 1, "GB": 2, "Ga": 3}[core_name]
        plus = list(master)
        minus = list(master)
        plus[index] = plus[index] + step * tangent_values[core_name]
        minus[index] = minus[index] - step * tangent_values[core_name]
        finite = (
            _contract_raw_cores(layout, *plus, inputs).log_density
            - _contract_raw_cores(layout, *minus, inputs).log_density
        ) / (2.0 * step)
        assert torch.allclose(analytical, finite, atol=5.0e-5, rtol=5.0e-4)
        gradient = getattr(vjp, field_name)
        assert torch.allclose(
            (analytical * cotangent).sum(),
            (tangent_values[core_name] * gradient).sum(),
            atol=2.0e-5,
            rtol=2.0e-5,
        )


def test_padded_rank_invariance():
    generator, layout, state, _, _, inputs = _fixture()
    masks = layout.padded_masks()
    changed = []
    for core, name in zip(state.master_cores, ("Gx", "Gn", "GB", "Ga")):
        noise = torch.randn(core.shape, generator=generator)
        changed.append(core + noise * (~masks[name]))
    reference = contract_log_density(state, inputs).log_density
    observed = _contract_raw_cores(layout, *changed, inputs).log_density
    assert torch.equal(reference, observed)
    for core, name in zip(state.master_cores, ("Gx", "Gn", "GB", "Ga")):
        assert torch.count_nonzero(core[~masks[name]]) == 0


def test_bf16_storage_fp32_master_parity():
    _, _, state, _, _, inputs = _fixture()
    master = contract_log_density(state, inputs, use_master=True).log_density
    stored = contract_log_density(state, inputs, use_master=False).log_density
    assert torch.allclose(master, stored, atol=2.0e-5, rtol=3.0e-2)


def test_repeated_initialization_determinism():
    _, layout, _, moments, _, _ = _fixture()
    first_parameters = make_initialization_parameters(
        layout, 8, seed=55, scale=0.2
    )
    second_parameters = make_initialization_parameters(
        layout, 8, seed=55, scale=0.2
    )
    first = initialize_tensor_ring(layout, *moments, first_parameters)
    second = initialize_tensor_ring(layout, *moments, second_parameters)
    for left, right in zip(first.master_cores, second.master_cores):
        assert torch.equal(left, right)
    for left, right in zip(first.storage_cores, second.storage_cores):
        assert torch.equal(left, right)
