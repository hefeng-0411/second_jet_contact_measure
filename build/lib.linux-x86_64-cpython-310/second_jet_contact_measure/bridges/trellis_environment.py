"""Read-only validation of TRELLIS imports, archives, and cached parameters."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

from ..errors import TrellisEnvironmentError


@dataclass(frozen=True)
class TrellisInspection:
    """Proven source and checkpoint conventions used by Protocol 1."""

    import_module: str
    entrypoint: Path
    cached_checkpoints: tuple[Path, ...]
    feature_keys: tuple[str, str]
    feature_coordinate_order: str
    feature_resolution: int
    ss_key: str
    ss_shape_semantics: str
    artifact_transform_equation: str
    camera_convention: str


class TrellisEnvironmentBridge:
    """Inspect TRELLIS without decoding or changing generation behavior."""

    def __init__(self, root: Path, entrypoint: Path, cache_snapshot: Path) -> None:
        self.root = root.resolve(strict=True)
        self.entrypoint = entrypoint.resolve(strict=True)
        self.cache_snapshot = cache_snapshot.resolve(strict=True)

    def inspect(self) -> TrellisInspection:
        """Compile the entrypoint, import core modules, and enumerate local weights."""
        try:
            compile(
                self.entrypoint.read_text(encoding="utf-8"),
                str(self.entrypoint),
                "exec",
            )
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            raise TrellisEnvironmentError(
                f"artifact path={self.entrypoint!s}; observed={exc!s}; "
                "required invariant=syntactically importable entrypoint"
            ) from exc
        root_text = str(self.root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        try:
            module = importlib.import_module("trellis.modules.sparse")
        except (ImportError, OSError, RuntimeError) as exc:
            raise TrellisEnvironmentError(
                f"artifact path={self.root!s}; field=trellis.modules.sparse; observed={exc!s}; "
                "required invariant=noninteractive import"
            ) from exc
        checkpoints = tuple(
            sorted(
                (
                    path
                    for path in self.cache_snapshot.rglob("*")
                    if path.is_file() and path.suffix in {".safetensors", ".json"}
                ),
                key=lambda path: str(path).encode(),
            )
        )
        if not checkpoints:
            raise TrellisEnvironmentError(
                f"artifact path={self.cache_snapshot!s}; observed checkpoints=0; "
                "required invariant=local parameter availability"
            )
        return TrellisInspection(
            module.__name__,
            self.entrypoint,
            checkpoints,
            ("indices", "patchtokens"),
            "x,y,z integer cells; sparse batch prefix b,x,y,z",
            64,
            "mean",
            "dense channel-first C,Nx,Ny,Nz with x,y,z spatial axes",
            "x_artifact = scale * x_raw + offset",
            "Blender OpenGL camera-to-world; negate columns y,z for OpenCV rays",
        )
