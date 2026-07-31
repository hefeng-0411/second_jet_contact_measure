"""Multi-metric, asset-gated early stopping for a nonconvex 3D objective."""

from __future__ import annotations

import math


class MultiMetricEarlyStopping:
    def __init__(self, *, min_steps: int, patience: int, min_relative_improvement: float) -> None:
        if min_steps <= 0 or patience <= 0 or min_relative_improvement < 0:
            raise ValueError("invalid early-stopping configuration")
        self.min_steps = min_steps
        self.patience = patience
        self.min_relative_improvement = min_relative_improvement
        self.best_key: tuple[float, ...] | None = None
        self.non_improving_validations = 0
        self.validations = 0
        self.observed_generations: set[int] = set()

    @staticmethod
    def _key(record: dict) -> tuple[float, ...]:
        return (
            float(record["validation_energy"]),
            float(record["lpips"]),
            -float(record["psnr"]),
            -float(record["ssim"]),
            float(record["geometric_residual"]),
        )

    def observe(self, record: dict, *, stationary_candidate: bool) -> bool:
        generation = record.get("generation")
        if generation is not None and int(generation) in self.observed_generations:
            return False
        values = self._key(record)
        if not all(math.isfinite(value) for value in values):
            return False
        eligible = bool(record["asset_valid"] and record["complete_coverage"] and record["finite_tensors"])
        if not eligible:
            return False
        if generation is not None:
            self.observed_generations.add(int(generation))
        self.validations += 1
        improved = False
        if self.best_key is None:
            improved = True
        else:
            # Require a meaningful gain in at least one objective while the
            # remaining quality dimensions do not regress beyond the same
            # relative tolerance. This is deliberately stricter than stopping
            # on training loss alone in a nonconvex reconstruction system.
            tolerance = self.min_relative_improvement
            gains = []
            stable = []
            for old, new in zip(self.best_key, values):
                scale = max(abs(old), 1.0e-12)
                gains.append((old - new) / scale > tolerance)
                stable.append((new - old) / scale <= tolerance)
            improved = any(gains) and all(stable)
        if improved:
            self.best_key = values
            self.non_improving_validations = 0
        else:
            self.non_improving_validations += 1
        return (
            eligible
            and int(record["global_step"]) >= self.min_steps
            and stationary_candidate
            and self.non_improving_validations >= self.patience
        )

    def state_dict(self) -> dict:
        return {
            "min_steps": self.min_steps,
            "patience": self.patience,
            "min_relative_improvement": self.min_relative_improvement,
            "best_key": self.best_key,
            "non_improving_validations": self.non_improving_validations,
            "validations": self.validations,
            "observed_generations": sorted(self.observed_generations),
        }

    def load_state_dict(self, state: dict) -> None:
        if (self.min_steps, self.patience, self.min_relative_improvement) != (
            int(state["min_steps"]),
            int(state["patience"]),
            float(state["min_relative_improvement"]),
        ):
            raise ValueError("early-stopping configuration mismatch")
        key = state.get("best_key")
        self.best_key = None if key is None else tuple(float(value) for value in key)
        self.non_improving_validations = int(state["non_improving_validations"])
        self.validations = int(state["validations"])
        self.observed_generations = {
            int(value) for value in state.get("observed_generations", [])
        }
