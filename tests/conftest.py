"""Shared physical artifact fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.data.artifact_schema import discover_artifact_schema
from second_jet_contact_measure.data.uid_manifest import build_uid_manifest


@pytest.fixture(scope="session")
def paths() -> PathConfig:
    """Return validated canonical development paths."""
    return PathConfig.from_sources()


@pytest.fixture(scope="session")
def schema(paths: PathConfig):
    """Return the inspected physical artifact schema."""
    return discover_artifact_schema(paths.dataset_root)


@pytest.fixture(scope="session")
def manifest(schema):
    """Return the stable complete UID manifest."""
    return build_uid_manifest(schema)


@pytest.fixture(scope="session")
def representative(manifest):
    """Return the first UID under bytewise ordering."""
    return manifest.entries[0]
