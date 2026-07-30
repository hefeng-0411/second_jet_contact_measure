"""Physical schema and manifest report construction."""

from __future__ import annotations

from dataclasses import asdict

from ..data.artifact_schema import ArtifactSchema
from ..data.uid_manifest import UIDManifest


def schema_report(schema: ArtifactSchema, manifest: UIDManifest) -> dict[str, object]:
    """Return exact schema, complete UID count, and deterministic exclusions."""
    return {
        "schema": schema.to_jsonable(),
        "complete_uid_count": len(manifest.entries),
        "first_uid": manifest.entries[0].uid if manifest.entries else None,
        "last_uid": manifest.entries[-1].uid if manifest.entries else None,
        "excluded": [
            {"uid": uid, "missing": list(missing)}
            for uid, missing in manifest.excluded
        ],
    }
