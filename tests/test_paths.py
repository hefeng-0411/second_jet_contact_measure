from pathlib import Path

import pytest

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.errors import ArtifactSchemaError


def test_environment_override_is_canonical(paths):
    override = {"engine_root": str(paths.engine_root)}
    resolved = PathConfig.from_sources(overrides=override)
    assert resolved.engine_root.is_absolute()
    assert resolved.engine_root == paths.engine_root


def test_relative_override_is_rejected():
    with pytest.raises(ArtifactSchemaError):
        PathConfig.from_sources(overrides={"engine_root": "relative"}, validate=False)
