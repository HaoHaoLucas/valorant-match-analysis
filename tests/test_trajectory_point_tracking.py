import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment import trajectory_point_tracking as tracking


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'fixture.pt'
    checkpoint.write_bytes(b'not a real checkpoint: adapter unit test')

    class Model:
        def track_frame(self, frame, query_points_xy=None, state=None):
            if state is None:
                xy = np.asarray(query_points_xy).copy()
                step = 1
            else:
                xy, step = state
                xy = xy + [1, 0]
                step += 1
            return xy, np.ones(len(xy), dtype=bool), (xy, step)

    model = Model()
    monkeypatch.setitem(sys.modules, 'tapnet.tapnextpp.votsp2026.model', SimpleNamespace(
        TAPNextPP=SimpleNamespace(from_checkpoint=lambda *args, **kwargs: model)))
    return tracking.TapNextPPAdapter(checkpoint, device='cpu')


def test_native_xy_and_inverse_crop(adapter):
    frame = np.zeros((40, 70, 3), np.uint8)
    first = adapter.start(frame, [tracking.PointQuery('a', (30.25, 12.5))])
    np.testing.assert_allclose(first.xy, [[30.25, 12.5]])
    mapped = tracking.crop_to_frame_xy(first.xy, [42, 17, 70, 40])
    np.testing.assert_allclose(mapped, [[72.25, 29.5]])
    np.testing.assert_allclose(tracking.frame_to_crop_xy(mapped, [42, 17, 70, 40]), first.xy)
    second = adapter.step(frame, frame_index=1)
    assert second.xy == [[31.25, 12.5]]
    assert second.provenance['anchor_sources'] == {'a': 'machine_candidate'}
    assert len(second.provenance['checkpoint_sha256']) == 64
    assert second.provenance['visibility_is_life_state'] is False


def test_no_overlap_or_query_set_mutation(adapter):
    frame = np.zeros((40, 70, 3), np.uint8)
    adapter.start(frame, [tracking.PointQuery('a', (30, 12))])
    with pytest.raises(ValueError, match='Nonconsecutive'):
        adapter.step(frame, frame_index=0)
    with pytest.raises(ValueError, match='Query collection changed'):
        adapter.step(frame, frame_index=1, query_ids=['replacement'])
    with pytest.raises(ValueError, match='geometry'):
        adapter.step(np.zeros((41, 70, 3), np.uint8), frame_index=1)
    result = adapter.start(frame, [tracking.PointQuery('b', (10, 20), frame_index=5)], frame_index=5)
    assert result.query_ids == ['b']
    assert adapter.state[1] == 1


def test_forward_reverse_share_weights_and_keep_states_independent(adapter):
    frame = np.zeros((40, 70, 3), np.uint8)
    adapter.start(frame, [tracking.PointQuery('a', (30, 12))])
    reverse = adapter.fork()
    reverse.start(frame, [tracking.PointQuery('a', (35, 12), frame_index=4,
        source='derived_forward_prediction')], frame_index=4, direction=-1)
    reverse.step(frame, frame_index=3)
    assert reverse.model is adapter.model
    assert adapter.frame_index == 0
    assert adapter.state[1] == 1
    assert reverse.state[1] == 2
    assert reverse.state is not adapter.state


def test_invalid_queries_rejected_before_state_change(adapter):
    frame = np.zeros((40, 70, 3), np.uint8)
    for queries in ([], [tracking.PointQuery('a', (90, 12))],
                    [tracking.PointQuery('a', (float('nan'), 12))],
                    [tracking.PointQuery('a', (1, 2)), tracking.PointQuery('a', (2, 3))]):
        with pytest.raises(ValueError):
            adapter.start(frame, queries)
    with pytest.raises(ValueError, match='anchored'):
        adapter.start(frame, [tracking.PointQuery('a', (1, 2), frame_index=5)])


def test_hash_mismatch_does_not_load_model(tmp_path):
    checkpoint = tmp_path / 'weights.pt'
    checkpoint.write_bytes(b'fixture')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        tracking.TapNextPPAdapter(checkpoint, expected_sha256='0' * 64)


def test_optional_cotracker_missing_weights_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        tracking.CoTracker3OfflineAdapter(tmp_path / 'absent.pth')
