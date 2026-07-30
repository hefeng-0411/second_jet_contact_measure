"""Public tensor contract serialization."""

from __future__ import annotations

from dataclasses import asdict
from typing import Sequence

from ..config.validation import TensorContract


def tensor_report(contracts: Sequence[TensorContract]) -> list[dict[str, object]]:
    """Convert tensor contracts into JSON-compatible ordered records."""
    return [asdict(contract) for contract in contracts]
