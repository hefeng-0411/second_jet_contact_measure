"""Public moment-to-state entry point for Protocol 2 initialization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config.protocol2 import Protocol2Config
from ..contact.moments import BasisMoments, SegmentedMoments
from .initialization import (
    InitializationParameters,
    initialize_tensor_ring,
    make_initialization_parameters,
)
from .layout import TensorRingLayout
from .state import TensorRingState


@dataclass(frozen=True)
class ContactMeasureMoments:
    """The four decoupled moments consumed by the tensor-ring initializer."""

    spatial: SegmentedMoments
    normal: BasisMoments
    curvature: BasisMoments
    appearance: BasisMoments


@dataclass(frozen=True)
class ContactMeasureInitialization:
    """Initialized Protocol 2 state together with its explicit linear maps."""

    state: TensorRingState
    parameters: InitializationParameters


def initialize_contact_measure_state(
    moments: ContactMeasureMoments,
    config: Protocol2Config,
    *,
    seed: int | None = None,
    parameters: InitializationParameters | None = None,
) -> ContactMeasureInitialization:
    """Construct ``C0`` from Protocol 1-derived moments without dense ``C``.

    Passing explicit parameters makes checkpoint reconstruction exact. When
    omitted, all maps are generated deterministically from ``seed`` (or the
    configuration's global seed) on the same device as the spatial moment.
    """
    config.validate()
    spatial = moments.spatial.normalized
    if spatial.ndim != 3:
        raise ValueError("spatial normalized moment must be [B,Nx,D]")
    batch_size, spatial_dimension, feature_dimension = spatial.shape
    if spatial_dimension != config.spatial_dimension:
        raise ValueError(
            f"spatial dimension {spatial_dimension} does not match "
            f"configured lattice {config.spatial_dimension}"
        )
    layout = TensorRingLayout(
        batch_size=batch_size,
        lattice_shape=config.lattice_shape,
        normal_dimension=config.normal_dimension,
        curvature_dimension=config.curvature_dimension,
        appearance_dimension=config.appearance_dimension,
        ranks=config.ranks,
    )
    if parameters is None:
        parameters = make_initialization_parameters(
            layout,
            feature_dimension,
            seed=config.global_seed if seed is None else seed,
            device=spatial.device,
        )
    state = initialize_tensor_ring(
        layout,
        spatial,
        moments.normal.values,
        moments.curvature.values,
        moments.appearance.values,
        parameters,
    )
    return ContactMeasureInitialization(state, parameters)
