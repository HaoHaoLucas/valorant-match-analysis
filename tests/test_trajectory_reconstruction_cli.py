import json
from pathlib import Path

import pytest

from src.vod_enrichment.trajectory_reconstruction import prepare_initialization, load_initialization, run, sha


def test_initialization_draft_never_promotes_machine_labels_and_uses_conditional_observation(tmp_path):
    players = [{'player_uid': f'p{i}', 'life_state': 'unknown', 'position': None,
                'identity_status': 'unassigned', 'detection_ids': []} for i in range(10)]
    players[0].update(identity_status='assigned', detection_ids=['d0'])
    raw = {'m:r:video_only': {'mode': 'video_only', 'observations': [
        {'view_valid': True, 'detections': [{'detection_id': 'd0', 'center_plot': [15, 20]}]}],
        'states': [{'video_ms': 123, 'round_uid': 'r', 'players': players}]}}
    source = tmp_path / 'predictions.json'
    source.write_text(json.dumps(raw))
    before = sha(source)
    out = prepare_initialization(source, tmp_path / 'draft.json')
    assert sha(source) == before
    assert not out['ready']
    assert out['maps']['m'][0]['proposal']['position'] == [15, 20]
    assert all(not p['verified'] for p in out['maps']['m'])
    assert out['maps']['m'][1]['proposal'] is None


def test_assisted_predictions_cannot_seed_video_initialization(tmp_path):
    source = tmp_path / 'predictions.json'
    source.write_text(json.dumps({'m:r:rib_assisted': {'mode': 'rib_assisted'}}))
    assert prepare_initialization(source, tmp_path / 'draft.json')['maps'] == {}


def source_bundle():
    return {'mode': 'video_only', 'asset_id': 'asset',
            'rounds': {'r': {'video_start_ms': 0, 'video_end_ms': 200}},
            'observations': [], 'states': [{'round_uid': 'r', 'video_ms': 123,
            'players': [{'player_uid': f'p{i}', 'life_state': 'unknown',
                         'identity_status': 'unassigned', 'detection_ids': []} for i in range(10)]}]}


def confirmed_initialization(tmp_path):
    source = tmp_path / 'predictions.json'
    source.write_text(json.dumps({'m:r:video_only': source_bundle()}))
    confirmed = {'version': 'trajectory-initialization-1', 'ready': True, 'reviewer': 'tester',
                 'source_sha256': sha(source), 'maps': {'m': [
                     {'player_uid': f'p{i}', 'verified': True, 'label_source': 'human_initialization',
                      'anchor': {'round_uid': 'r', 'video_ms': 123, 'position': [i, 20]}}
                     for i in range(10)]}}
    path = tmp_path / 'initialization.json'
    path.write_text(json.dumps(confirmed))
    return source, path, confirmed


def test_confirmed_initialization_accepts_multiple_clear_frames_in_one_session(tmp_path):
    source, path, confirmed = confirmed_initialization(tmp_path)
    anchors = load_initialization(path, source)['m']
    assert len(anchors) == 10 and all(a['source'] == 'human_initialization' for a in anchors)
    confirmed['maps']['m'][0]['anchor']['video_ms'] = 124
    path.write_text(json.dumps(confirmed))
    assert load_initialization(path, source)['m'][0]['video_ms'] == 124
    confirmed['maps']['m'][0]['anchor']['video_ms'] = 123
    confirmed['maps']['m'][0]['label_source'] = 'machine_proposal'
    path.write_text(json.dumps(confirmed))
    with pytest.raises(ValueError, match='human confirmation'):
        load_initialization(path, source)
    source.write_text(source.read_text() + ' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_initialization(path, source)


def test_hash_resume_reuses_verified_outputs_and_rejects_tampering(tmp_path):
    source, _, _ = confirmed_initialization(tmp_path)
    output = tmp_path / 'out'
    first = run(source, output, sampling='source')
    second = run(source, output, sampling='source', resume=True)
    assert first == second
    sidecar = Path(first['bundles'][0]['file'])
    sidecar.write_text(sidecar.read_text() + ' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        run(source, output, sampling='source', resume=True)


def test_draft_proposals_keep_each_players_clear_frame(tmp_path):
    b = source_bundle()
    b['states'][0]['players'][0].update(position=[10, 20], identity_status='assigned')
    later = json.loads(json.dumps(b['states'][0]))
    later['video_ms'] = 150
    later['players'][1].update(position=[30, 40], identity_status='assigned')
    b['states'].append(later)
    source = tmp_path / 'predictions.json'
    source.write_text(json.dumps({'m:r:video_only': b}))
    draft = prepare_initialization(source, tmp_path / 'draft.json')
    assert {p['proposal']['video_ms'] for p in draft['maps']['m'] if p['proposal']} == {123, 150}
    with pytest.raises(ValueError, match='confirmed'):
        load_initialization(tmp_path / 'draft.json', source)


def test_map_identity_requires_frame_confirmation_and_preserves_unknown_intervals(tmp_path):
    source, path, confirmed = confirmed_initialization(tmp_path)
    crop = tmp_path / 'crop.png'
    crop.write_bytes(b'candidate-crop')
    frame = tmp_path / 'frame.png'
    frame.write_bytes(b'native-frame')
    candidate = dict(candidate_id='c', video_ms=1000, crop_path=str(crop), crop_sha256=sha(crop),
                     frame_path=str(frame), frame_sha256=sha(frame),
                     map_partition='template_match_map_time_unconfirmed')
    confirmed['anchor_sets'] = {'m': {'candidates': [candidate]}}
    anchor = dict(scope='map_identity', candidate_id='c', video_ms=1000, position=[10, 20])
    confirmed['maps']['m'][0]['anchor'] = anchor
    def load():
        path.write_text(json.dumps(confirmed))
        return load_initialization(path, source)
    with pytest.raises(ValueError, match='frame map confirmation'):
        load()
    anchor.update(map_frame_confirmed=True, map_interval_confirmed=False)
    assert load()['m'][0]['map_interval_confirmed'] is False
    candidate['map_partition'] = 'unknown_map'
    with pytest.raises(ValueError, match='Unknown-map'):
        load()
    candidate['map_partition'] = 'confirmed_map'
    frame.write_bytes(b'changed-frame')
    with pytest.raises(ValueError, match='frame hash mismatch'):
        load()


def test_round_candidate_anchor_rejects_corrupt_native_frame_without_fallback(tmp_path):
    source, path, confirmed = confirmed_initialization(tmp_path)
    crop = tmp_path / 'crop.png'; crop.write_bytes(b'crop')
    frame = tmp_path / 'frame.png'; frame.write_bytes(b'frame')
    c = dict(candidate_id='c', video_ms=123, crop_path=str(crop), crop_sha256=sha(crop),
             frame_path=str(frame), frame_sha256=sha(frame), map_partition='confirmed_map')
    confirmed['anchor_sets'] = {'m': {'candidates': [c]}}
    confirmed['maps']['m'][0]['anchor']['candidate_id'] = 'c'
    path.write_text(json.dumps(confirmed))
    assert load_initialization(path, source)['m'][0]['candidate_id'] == 'c'
    frame.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='frame hash mismatch'):
        load_initialization(path, source)
