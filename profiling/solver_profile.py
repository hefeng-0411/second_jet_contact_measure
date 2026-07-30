"""Newton, GMRES, HVP, residual, and adjoint statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
import statistics


@dataclass
class SolverProfile:
    newton_iterations: list[int] = field(default_factory=list)
    gmres_iterations: list[int] = field(default_factory=list)
    hvp_counts: list[int] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    energy_law_residuals: list[float] = field(default_factory=list)
    adjoint_iterations: list[int] = field(default_factory=list)
    adjoint_residuals: list[float] = field(default_factory=list)

    def report(self) -> dict[str, object]:
        def summary(values: list[float] | list[int]) -> dict[str, float]:
            if not values:
                return {"count": 0, "mean": 0.0, "maximum": 0.0}
            return {
                "count": len(values),
                "mean": statistics.fmean(values),
                "maximum": float(max(values)),
            }

        return {
            "newton_iterations": summary(self.newton_iterations),
            "gmres_iterations": summary(self.gmres_iterations),
            "hvp_counts": summary(self.hvp_counts),
            "residuals": summary(self.residuals),
            "energy_law_residuals": summary(self.energy_law_residuals),
            "adjoint_iterations": summary(self.adjoint_iterations),
            "adjoint_residuals": summary(self.adjoint_residuals),
        }
