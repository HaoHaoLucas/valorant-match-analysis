import copy

from src.vod_enrichment import utility_cache as cache


def test_only_matching_versioned_cache_can_be_reused(tmp_path):
    path = tmp_path / 'round.json'
    path.write_text('{"samples": [1]}')
    assert cache.read(path, 'current') is None
    cache.write(path, 'old-alignment', {'samples': [1]})
    assert cache.read(path, 'current') is None
    assert cache.read(path, 'old-alignment') == {'samples': [1]}
    path.write_text('{interrupted')
    assert cache.read(path, 'current') is None


def test_native_evidence_follows_track_identity_not_index():
    a = {'samples': [{'video_ms': 100, 'center': [1, 2]}]}
    b = {'samples': [{'video_ms': 100, 'center': [50, 60]}]}
    records = {'0': {'first': ['a']}, '1': {'first': ['b']}}
    packed = cache.pack_native([a, b], records)
    assert cache.unpack_native([b, a], packed) == {'0': records['1'], '1': records['0']}
    changed = copy.deepcopy(a)
    changed['samples'][0]['video_ms'] = 200
    assert cache.unpack_native([changed, b], packed) is None
    assert cache.unpack_native([a], packed) is None
    assert cache.unpack_native([a, b], None) is None


def test_refinement_fingerprint_invalidates_source_alignment_and_track_changes():
    tracks = [{'source': 1}, {'source': 2}]
    fingerprint = cache.native_fingerprint('scan1', {'clock': 1}, tracks)
    assert fingerprint == cache.native_fingerprint('scan1', {'clock': 1}, tracks[::-1])
    assert fingerprint != cache.native_fingerprint('scan2', {'clock': 1}, tracks)
    assert fingerprint != cache.native_fingerprint('scan1', {'clock': 2}, tracks)
    assert fingerprint != cache.native_fingerprint('scan1', {'clock': 1}, tracks[:1])
