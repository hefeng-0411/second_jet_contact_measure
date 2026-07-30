"""Canonical, overridable filesystem configuration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping

from ..errors import ArtifactSchemaError


_DEFAULTS = {
    "trellis_root": "/mnt/sda/hf/MVG/Base/TRELLIS",
    "vggt_root": "/mnt/sda/hf/MVG/Base/vggt",
    "meshfleet_root": "/mnt/sda/hf/MVG/Base/MeshFleet",
    "dataset_root": "/mnt/sda/hf/MVG/Base/dataset/c9028d206944a33af776f1b6967a6d82af385e97",
    "engine_root": "/mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure",
    "trellis_inference_entry": "/mnt/sda/hf/MVG/Base/TRELLIS/app.py",
    "vggt_inference_entry": "/mnt/sda/hf/MVG/Base/vggt/demo_gradio.py",
}


@dataclass(frozen=True)
class PathConfig:
    """Absolute roots used only at integration boundaries."""

    trellis_root: Path
    vggt_root: Path
    meshfleet_root: Path
    dataset_root: Path
    engine_root: Path
    trellis_inference_entry: Path
    vggt_inference_entry: Path

    @classmethod
    def from_sources(
        cls,
        overrides: Mapping[str, str | os.PathLike[str]] | None = None,
        config_file: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
        validate: bool = True,
    ) -> "PathConfig":
        """Resolve CLI overrides over environment, JSON configuration, and defaults.

        Contract: every returned field is an absolute canonical ``Path``. Mandatory
        roots and entrypoints must exist when ``validate`` is true. Failures raise
        ``ArtifactSchemaError`` and never substitute a working directory.
        """
        env = os.environ if environ is None else environ
        values: dict[str, str | os.PathLike[str]] = dict(_DEFAULTS)
        if config_file is not None:
            config_path = Path(config_file).expanduser()
            if not config_path.is_absolute():
                raise ArtifactSchemaError(
                    f"configuration path={config_path!s}; required invariant=absolute path"
                )
            with config_path.open("r", encoding="utf-8") as handle:
                decoded = json.load(handle)
            if not isinstance(decoded, dict):
                raise ArtifactSchemaError(
                    f"configuration path={config_path!s}; observed={type(decoded).__name__}; "
                    "required invariant=JSON object"
                )
            for name in _DEFAULTS:
                if name in decoded:
                    values[name] = decoded[name]
        for name in _DEFAULTS:
            env_name = f"SJCM_{name.upper()}"
            if env_name in env:
                values[name] = env[env_name]
        if overrides is not None:
            unknown = set(overrides) - set(_DEFAULTS)
            if unknown:
                raise ArtifactSchemaError(
                    f"field={sorted(unknown)}; required invariant=known path override"
                )
            values.update(overrides)

        canonical: dict[str, Path] = {}
        for name, raw in values.items():
            path = Path(raw).expanduser()
            if not path.is_absolute():
                raise ArtifactSchemaError(
                    f"field={name}; observed={path!s}; required invariant=absolute root"
                )
            canonical[name] = path.resolve(strict=False)
        result = cls(**canonical)
        if validate:
            result.validate()
        return result

    def validate(self) -> None:
        """Validate root and entrypoint existence without writing to them."""
        for field in fields(self):
            value = getattr(self, field.name)
            if not value.exists():
                raise ArtifactSchemaError(
                    f"field={field.name}; artifact path={value!s}; observed=missing; "
                    "required invariant=existing canonical path"
                )
        if not self.trellis_inference_entry.is_file():
            raise ArtifactSchemaError(
                f"artifact path={self.trellis_inference_entry!s}; required invariant=file"
            )
        if not self.vggt_inference_entry.is_file():
            raise ArtifactSchemaError(
                f"artifact path={self.vggt_inference_entry!s}; required invariant=file"
            )
        for entry, root, label in (
            (self.trellis_inference_entry, self.trellis_root, "trellis"),
            (self.vggt_inference_entry, self.vggt_root, "vggt"),
        ):
            if not entry.is_relative_to(root):
                raise ArtifactSchemaError(
                    f"field={label}_inference_entry; artifact path={entry!s}; "
                    f"required invariant=descendant of {root!s}"
                )

    def as_environment(self) -> dict[str, str]:
        """Return the immutable path mapping using required environment names."""
        return {
            f"SJCM_{field.name.upper()}": str(getattr(self, field.name))
            for field in fields(self)
        }
