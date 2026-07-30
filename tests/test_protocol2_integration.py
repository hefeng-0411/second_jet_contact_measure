import torch

from second_jet_contact_measure.anchors.cross_lattice import compact_anchor_interpolation
from second_jet_contact_measure.anchors.feature_anchors import project_feature_anchors
from second_jet_contact_measure.anchors.sparse_structure import (
    project_structure_anchors,
)
from second_jet_contact_measure.basis.appearance import appearance_basis
from second_jet_contact_measure.basis.bspline import cubic_bspline_support
from second_jet_contact_measure.basis.curvature import curvature_basis
from second_jet_contact_measure.basis.spherical import real_spherical_harmonics
from second_jet_contact_measure.contact.contact_features import contact_features
from second_jet_contact_measure.contact.moments import (
    basis_moments,
    combine_spatial_moments,
    spatial_anchor_moments,
    spatial_contact_moments,
)
from second_jet_contact_measure.contact.reliability import contact_reliability
from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.sparse_archives import (
    load_feature_archives,
    load_ss_archives,
)
from second_jet_contact_measure.geometry.curvature_operator import curvature_geometry
from second_jet_contact_measure.geometry.pointmap_jets import pointmap_jets
from second_jet_contact_measure.tensor_ring.contraction import (
    RingBasisInputs,
    contract_density,
)
from second_jet_contact_measure.config.protocol2 import Protocol2Config
from second_jet_contact_measure.tensor_ring.pipeline import (
    ContactMeasureMoments,
    initialize_contact_measure_state,
)


def test_one_uid_protocol1_to_protocol2_initialization(representative):
    generator = torch.Generator().manual_seed(77)
    box = parse_bounding_box(representative.bounding_box)
    features = load_feature_archives([representative.features])
    structure = load_ss_archives([representative.ss_latents])
    anchor_dimension = 8
    feature_rows = slice(0, min(96, features.values.shape[0]))
    structure_rows = slice(0, 96)
    feature_anchors = project_feature_anchors(
        features.positions_normalized[feature_rows],
        features.values[feature_rows],
        torch.randn((32, anchor_dimension), generator=generator) * 0.03,
        torch.randn((32,), generator=generator) * 0.03,
        torch.tensor(0.0),
    )
    structure_anchors = project_structure_anchors(
        structure.positions_normalized[structure_rows],
        structure.values[structure_rows],
        torch.randn((8, anchor_dimension), generator=generator) * 0.03,
        torch.randn((8,), generator=generator) * 0.03,
        torch.tensor(0.0),
    )
    rows, columns = torch.meshgrid(
        torch.linspace(-0.8, 0.8, 7),
        torch.linspace(-0.8, 0.8, 7),
        indexing="ij",
    )
    points = torch.stack(
        (columns, rows, 0.12 * (columns.square() + rows.square())), dim=-1
    )[None, None]
    geometry = curvature_geometry(
        pointmap_jets(points, torch.ones((1, 1), dtype=torch.bool)),
        box.metric[None],
    )
    valid_indices = torch.nonzero(
        geometry.validity_mask.reshape(-1), as_tuple=False
    ).flatten()[:8]
    contact_positions = points.reshape(-1, 3).index_select(0, valid_indices)
    normals = geometry.normals.reshape(-1, 3).index_select(0, valid_indices)
    mean = geometry.mean_curvature.reshape(-1).index_select(0, valid_indices)
    gaussian = geometry.gaussian_curvature.reshape(-1).index_select(
        0, valid_indices
    )
    feature_prior, feature_density = compact_anchor_interpolation(
        contact_positions, feature_anchors, box.metric, 0.5
    )
    structure_prior, structure_density = compact_anchor_interpolation(
        contact_positions, structure_anchors, box.metric, 0.5
    )
    ray_directions = torch.nn.functional.normalize(
        torch.randn((8, 3), generator=generator), dim=1
    )
    image_jets = torch.zeros((8, 32), dtype=torch.bfloat16)
    image_jets[:, :3] = 0.5
    confidence = torch.full((8,), 0.9)
    reliability = contact_reliability(
        torch.ones((4, 2), dtype=torch.bool),
        torch.ones((4, 2), dtype=torch.bool),
        confidence.reshape(4, 2),
        (feature_density + structure_density).reshape(4, 2),
        torch.full((4, 2), 0.5),
    )
    contact = contact_features(
        image_jets,
        ray_directions,
        torch.linspace(0.2, 0.9, 8),
        normals,
        mean,
        gaussian,
        feature_prior,
        structure_prior,
        confidence,
        output_dimension=64,
        validity_mask=reliability.validity_mask.reshape(-1),
    )
    lattice_shape = (6, 6, 6)
    support = cubic_bspline_support(
        contact_positions,
        lattice_shape,
        metric_inverse=box.metric_inverse,
        storage_dtype=torch.float32,
    )
    batch_indices = torch.zeros(8, dtype=torch.int64)
    spatial = spatial_contact_moments(
        batch_indices,
        support,
        contact.values.float(),
        reliability.normalized.reshape(-1),
        1,
    )
    feature_spatial = spatial_anchor_moments(
        torch.zeros(feature_anchors.positions.shape[0], dtype=torch.int64),
        feature_anchors,
        lattice_shape,
        1,
        metric_inverse=box.metric_inverse,
        output_dimension=64,
    )
    structure_spatial = spatial_anchor_moments(
        torch.zeros(structure_anchors.positions.shape[0], dtype=torch.int64),
        structure_anchors,
        lattice_shape,
        1,
        metric_inverse=box.metric_inverse,
        output_dimension=64,
    )
    combined_spatial = combine_spatial_moments(
        (spatial, feature_spatial, structure_spatial),
        (1.0, 0.2, 0.2),
    )
    normal_basis = real_spherical_harmonics(normals, 1)
    curvature = curvature_basis(mean, gaussian, 1)
    appearance = appearance_basis(image_jets[:, :3].float(), 4)
    normal_moment = basis_moments(
        batch_indices,
        normal_basis,
        contact.values.float(),
        reliability.normalized.reshape(-1),
        1,
    )
    curvature_moment = basis_moments(
        batch_indices,
        curvature,
        contact.values.float(),
        reliability.normalized.reshape(-1),
        1,
    )
    appearance_moment = basis_moments(
        batch_indices,
        appearance,
        contact.values.float(),
        reliability.normalized.reshape(-1),
        1,
    )
    config = Protocol2Config(
        lattice_shape=lattice_shape,
        normal_degree=1,
        curvature_degree=1,
        appearance_dimension=4,
        ranks=(5, 6, 7),
        global_seed=91,
    )
    initialized = initialize_contact_measure_state(
        ContactMeasureMoments(
            combined_spatial,
            normal_moment,
            curvature_moment,
            appearance_moment,
        ),
        config,
    )
    state = initialized.state
    contraction = contract_density(
        state,
        RingBasisInputs(
            batch_indices,
            support,
            normal_basis,
            curvature,
            appearance,
        ),
    )
    assert contraction.density.shape == (8,)
    assert torch.isfinite(contraction.density).all()
    assert (contraction.density > 0).all()
    state.validate()
