"""Read-only integration boundaries for VGGT and TRELLIS."""

from .trellis_environment import TrellisEnvironmentBridge
from .vggt_geometry import VGGTGeometryBridge

__all__ = ["TrellisEnvironmentBridge", "VGGTGeometryBridge"]
