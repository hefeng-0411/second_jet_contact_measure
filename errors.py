"""Structured failures for Protocol 1 invariants."""


class SJCMError(RuntimeError):
    """Base class for deterministic engine failures."""


class ArtifactSchemaError(SJCMError):
    """A physical artifact violates its declared schema."""


class CameraConventionError(SJCMError):
    """A camera matrix or coordinate convention is invalid."""


class IntrinsicResolutionError(SJCMError):
    """Camera intrinsics cannot be resolved from authoritative data."""


class BoundingBoxError(SJCMError):
    """A bounding box is missing, degenerate, or inconsistent."""


class CoordinateChartError(SJCMError):
    """A coordinate-chart operation violates its domain."""


class SparseArchiveError(SJCMError):
    """A sparse archive cannot be canonicalized without ambiguity."""


class PinnedMemoryError(SJCMError):
    """Required page-locked host memory is unavailable or invalid."""


class TensorLayoutError(SJCMError):
    """A tensor has an invalid dtype, shape, device, or stride."""


class VGGTBridgeError(SJCMError):
    """The local VGGT boundary cannot provide the required geometry."""


class TrellisEnvironmentError(SJCMError):
    """The local TRELLIS boundary violates an environment invariant."""


class CudaBuildError(SJCMError):
    """A required CUDA build or launch failed."""


class HardwareTopologyError(SJCMError):
    """Visible accelerator topology does not meet the active profile."""


class ImplicitSolverError(SJCMError):
    """A synchronized implicit forward or adjoint solve requires a retry."""

    def __init__(self, phase: str, residual: float) -> None:
        self.phase = str(phase)
        self.residual = float(residual)
        super().__init__(
            f"Protocol 3 implicit {self.phase} solve failed residual={self.residual}"
        )
