"""Machine-readable Protocol 1 diagnostics."""

from .environment_report import collect_environment_report
from .gpu_topology_report import collect_gpu_topology

__all__ = ["collect_environment_report", "collect_gpu_topology"]
