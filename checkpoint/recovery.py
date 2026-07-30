"""Committed checkpoint discovery."""

from __future__ import annotations

import json
from pathlib import Path


def latest_committed_checkpoint(root: str | Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for path in Path(root).glob("step_*"):
        if path.name.endswith(".tmp") or not path.is_dir():
            continue
        manifest = path / "manifest.json"
        if not manifest.is_file():
            continue
        value = json.loads(manifest.read_text())
        if value.get("status") == "COMMITTED":
            candidates.append((int(value["step"]), path))
    return max(candidates)[1] if candidates else None
