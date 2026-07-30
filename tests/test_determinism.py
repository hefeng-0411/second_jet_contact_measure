from second_jet_contact_measure.data.sparse_archives import load_feature_archives


def test_manifest_and_archive_are_repeatable(manifest, representative):
    assert manifest.uids == tuple(manifest.uids)
    first = load_feature_archives([representative.features])
    second = load_feature_archives([representative.features])
    assert first.offsets.equal(second.offsets)
    assert first.coordinates.equal(second.coordinates)
    assert first.values.equal(second.values)
