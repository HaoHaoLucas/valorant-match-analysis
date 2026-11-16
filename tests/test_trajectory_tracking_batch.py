"""Resumption must restore recurrent state without replaying committed frames."""
import argparse
import hashlib
import json

import numpy as np
import pytest

from src.vod_enrichment import trajectory_tracking_batch as batch
from src.vod_enrichment.trajectory_point_tracking import PointTrackFrame


def test_interrupted_batch_resumes_exact_next_state(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    calls = []

    class FakeTracker:
        fail = True
        metadata = {'backend': 'test'}

        def __init__(self, *args, **kwargs):
            self.reset()

        def reset(self):
            self.state = None

        def fork(self):
            return FakeTracker()

        def start(self, frame, queries, frame_index, direction):
            self.state = {'sum': 0}
            self.queries, self.direction = queries, direction
            self.frame_index = frame_index-direction
            return self.step(frame, frame_index=frame_index)

        def step(self, frame, frame_index):
            if self.fail and frame_index == 4 and self.direction == 1:
                raise RuntimeError('simulated interruption')
            assert frame_index == self.frame_index+self.direction
            self.state['sum'] += frame_index+1
            self.frame_index = frame_index
            calls.append((self.direction, frame_index, self.state['sum']))
            return PointTrackFrame(frame_index, [q.query_id for q in self.queries],
                                   [[float(self.state['sum']), 1.]], [True], {})

    def observation(i):
        return {'obs_id': str(i), 'round_uid': 'r', 'video_ms': i*10., 'view_valid': True,
                'roi_px': [0, 0, 10, 10], 'detections': [{'detection_id': str(i), 'center_px': [1., 1.]}]}

    media, checkpoint = tmp_path/'media', tmp_path/'checkpoint'
    media.write_bytes(b'media')
    checkpoint.write_bytes(b'checkpoint')
    predictions, config = tmp_path/'predictions.json', tmp_path/'config.json'
    predictions.write_text(json.dumps({'map:r:video_only': {'observations': [observation(0), observation(5)],
        'rounds': {'r': {'video_start_ms': 0., 'video_end_ms': 50.}}}}))
    config.write_text(json.dumps({'sources': {'map': {'media_path': str(media),
        'registration': {'homography': np.eye(3).tolist()}}}}))
    args = argparse.Namespace(predictions=str(predictions), config=str(config), bundle='map:r:video_only',
        checkpoint=str(checkpoint), source_root=str(tmp_path), expected_sha256=hashlib.sha256(b'checkpoint').hexdigest(),
        output=str(tmp_path/'out'), chunk_frames=2, device='cpu', prepare_only=False)
    monkeypatch.setattr(batch, 'TapNextPPAdapter', FakeTracker)
    monkeypatch.setattr(batch.subprocess, 'check_output', lambda *a, **k: 'testcommit')
    monkeypatch.setattr(batch, 'decode_native', lambda *a: ([np.zeros((10,10,3), dtype=np.uint8)]*6,
        [i*10. for i in range(6)], list(range(6)), '1/100'))
    with pytest.raises(RuntimeError, match='simulated'):
        batch.run(args)
    assert calls == [(1, 0, 1), (1, 1, 3), (1, 2, 6), (1, 3, 10)]
    FakeTracker.fail = False
    report = batch.run(args)
    assert calls[4:6] == [(1, 4, 15), (1, 5, 21)]
    assert len(calls) == 12  # Six forward + six backward; no committed-frame replay.
    assert report['completed_frames'] == {'forward': 6, 'backward': 6}
    assert report['accuracy_accepted'] is False
    cli = json.loads((tmp_path/'out'/'cli-tracking-native-pts.json').read_text())
    assert cli['map:r:video_only'][-1]['anchor']['video_ms'] == 50.
    assert cli['map:r:video_only'][-1]['video_ms'] == 0.
    checkpoint_chunk = next((tmp_path/'out'/'forward').glob('*.pt'))
    checkpoint_chunk.write_bytes(b'corrupted')
    with pytest.raises(RuntimeError, match='Resume chunk corrupted'):
        batch.run(args)
