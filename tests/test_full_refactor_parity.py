import hashlib
import json
from pathlib import Path

from second_jet_contact_measure.data.artifact_schema import (
    discover_artifact_schema,
)
from second_jet_contact_measure.data.uid_manifest import build_uid_manifest


def test_retained_manifest_cache_preserves_exact_dataset_order(paths):
    schema_first = discover_artifact_schema(paths.dataset_root)
    schema_second = discover_artifact_schema(paths.dataset_root)
    manifest_first = build_uid_manifest(schema_first)
    manifest_second = build_uid_manifest(schema_second)
    assert schema_first is schema_second
    assert manifest_first is manifest_second
    assert len(manifest_first.entries) == 1357
    first_hash = hashlib.sha256(
        json.dumps(manifest_first.uids).encode()
    ).hexdigest()
    second_hash = hashlib.sha256(
        json.dumps(manifest_second.uids).encode()
    ).hexdigest()
    assert first_hash == second_hash
