from copy import deepcopy

import numpy as np

from src.vod_enrichment import trajectory_route_replay_view as replay


def test_replay_title_requires_geometry_text_color_and_confidence():
    header = np.full((108, 420, 3), [130, 130, 30], np.uint8)
    box = [[125, 24], [293, 23], [293, 54], [125, 54]]
    def read(word='REPLAY', corners=box, score=.98):
        return lambda _: ([[corners, word, score]], None)
    assert replay._title(header, read())
    assert not replay._title(header, read('ROUND 15'))
    assert not replay._title(header, read(score=.89))
    assert not replay._title(header, read(corners=[[0,0],[44,0],[44,20],[0,20]]))
    assert not replay._title(np.full_like(header, 130), read())


def test_replay_interval_edges_and_singleton(monkeypatch):
    monkeypatch.setattr(replay, '_header', lambda frame: frame)
    monkeypatch.setattr(replay, '_title', lambda frame, ocr: 330 <= frame <= 880 or frame == 1500)
    def decode(path, left, right, fps=None):
        step = 250 if fps else 10
        yield from ((i,i) for i in range(0, 2001, step) if left <= i < right)
    monkeypatch.setattr(replay, 'frames', decode)
    result = replay.scan('fixture', 0, 2000, ocr=object())
    assert result['intervals'] == [dict(start_ms=330, end_ms=880, native_ocr_ms=[500,750])]


def test_mask_keeps_source_and_resumed_observation():
    rows = [dict(video_ms=t, players=[dict(player_uid='a', position=[2,4], position_source='observed',
                                           observation_ids=['face'], camera_gap_estimate={'position':[2,4]})],
                 view_valid=True, validity={'layout_valid':True}) for t in (1,2,3,4)]
    bundle = dict(frames=rows, observations=[{'video_ms':1},{'video_ms':2},{'video_ms':4}])
    old = deepcopy(bundle)
    result = replay.mask(bundle, dict(intervals=[dict(start_ms=2, end_ms=3)]))
    assert old == bundle
    assert result['observations'] == [{'video_ms':1},{'video_ms':4}]
    for f in result['frames'][1:3]:
        state = f['players'][0]
        assert not f['view_valid'] and f['validity']['broadcast_replay']
        assert state['method'] == 'broadcast_replay' and state['position'] is None
        assert state['observation_ids'] == [] and 'camera_gap_estimate' not in state
    assert result['frames'][-1]['players'][0]['break_before']
    assert result['frames'][-1]['players'][0]['observation_ids'] == ['face']
