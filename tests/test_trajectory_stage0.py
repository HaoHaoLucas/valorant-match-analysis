import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.vod_enrichment import store
from src.vod_enrichment import trajectory_stage0 as stage
from src.vod_enrichment.trajectory_schema import (
    ClockSpan, PlayerState, RawObservation, TrajectoryBundle, VideoInput, classify_round_time,
    formal_verdict_allowed, load_video_input, migrate_video_input,
)

ORIGINAL_ACCEPTANCE_CONFIG = stage.acceptance_config


def video_input():
    return {'asset_id': 'asset', 'map_uid': 'video-local', 'map_name': 'split',
            'roster': [{'player_uid': f'p{i}', 'team_uid': f't{i // 5}', 'name': f'Name {i}', 'agent': 'omen'} for i in range(10)],
            'roster_verified': True, 'roster_reviewer': 'reviewer',
            'roster_evidence': [{'asset_id': 'asset', 'video_ms': 10, 'frame_ms': 16.7}],
            'rounds': [{'round_uid': 'r1', 'round_num': 1, 'verified': True, 'reviewer': 'reviewer', 'reviewer_type': 'human',
                        'evidence': [{'asset_id': 'asset', 'video_ms': 10, 'frame_ms': 16.7}],
                        'spans': [{'video_start_ms': 0, 'video_end_ms': 10000, 'kind': 'live', 'source': 'manual_video'}]}]}


@pytest.mark.parametrize('modern', [False, True])
def test_cli_structural_check_does_not_grant_formal_acceptance(tmp_path, monkeypatch, capsys, modern):
    import sys
    path = tmp_path / 'input.json'
    value = VideoInput.model_validate(video_input())
    store.atomic_json(path, migrate_video_input(value) if modern else value.model_dump())
    monkeypatch.setattr(sys, 'argv', ['trajectory_stage0', 'check', str(path)])
    stage.main()
    result = json.loads(capsys.readouterr().out)
    assert result['contract_valid'] is True
    assert result['formal_acceptance'] is False
    assert result['formal_schema_eligible'] is modern


def test_video_input_never_reads_replay_or_derivative_configs(tmp_path, monkeypatch):
    data = video_input()
    path = tmp_path / 'input.json'; store.atomic_json(path, data)
    original = Path.open
    def guarded(file, *args, **kwargs):
        if file.resolve() != path.resolve():
            raise AssertionError(f'Unexpected input read: {file}')
        return original(file, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    value = load_video_input(path)
    assert value.mode == 'video_only'
    assert value.rounds[0].spans[0].action_time(500) is None


@pytest.mark.parametrize('mutation', [
    lambda d: d.update(rib_map_id='270-m1'),
    lambda d: d['rounds'][0]['spans'][0].update(source='rib_assisted'),
    lambda d: d['roster'].append(d['roster'][0]),
    lambda d: d['rounds'][0]['evidence'][0].update(asset_id='other'),
    lambda d: d['rounds'][0].update(reviewer_type='assistant_visual_review'),
])
def test_input_rejects_leaks_and_false_human_verification(mutation):
    data = video_input(); mutation(data)
    with pytest.raises(ValueError):
        VideoInput.model_validate(data)


def test_clock_unknown_and_half_open_known_spans():
    span = ClockSpan(video_start_ms=100, video_end_ms=200, kind='live', source='manual_video')
    assert span.action_time(150) is None
    known = span.model_copy(update={'action_start_ms': 0, 'action_end_ms': 100, 'error_ms': 20})
    assert known.action_time(150) == 50
    assert known.action_time(200) is None
    assert known.model_copy(update={'kind': 'replay'}).action_time(150) is None
    with pytest.raises(ValueError, match='components'):
        ClockSpan(**{**span.model_dump(), 'error_ms': 5, 'clock_fit_error_ms': 10})


def state(t=100, uid='s1'):
    players = [{'player_uid': f'p{i}', 'life_state': 'alive', 'life_segment_id': 'life1',
                'identity_status': 'unassigned', 'obs_status': 'unknown', 'unknown_reason': 'gap'} for i in range(10)]
    return {'state_id': uid, 'round_uid': 'r1', 'video_ms': t, 'mode': 'video_only', 'view_valid': True, 'players': players}


@pytest.mark.parametrize('patch', [
    {'life_state': 'dead', 'obs_status': 'unknown'},
    {'obs_status': 'observed', 'position': [10, 20], 'detection_ids': ['d']},
    {'obs_status': 'predicted', 'identity_status': 'assigned', 'position': [10, 20], 'unknown_reason': None},
    {'position': [10, 20]},
    {'identity_conf': .9},
])
def test_invalid_player_states_fail(patch):
    player = state()['players'][0]; player.update(patch)
    with pytest.raises(ValueError):
        PlayerState.model_validate(player)


def test_dead_null_and_resurrection_through_unknown():
    first = state()
    dead = state(200, 's2'); dead['players'][0].update(life_state='dead', obs_status=None, unknown_reason=None)
    unknown = state(300, 's3'); unknown['players'][0].update(life_state='unknown')
    last = state(400, 's4')
    with pytest.raises(ValueError, match='Resurrection'):
        TrajectoryBundle(mode='video_only', states=[first, dead, unknown, last])
    last['players'][0]['life_segment_id'] = 'life2'
    TrajectoryBundle(mode='video_only', states=[first, dead, unknown, last])


def test_duplicate_pts_modes_and_anchor_evidence():
    a = state(); b = state(100, 's2')
    with pytest.raises(ValueError, match='PTS'):
        TrajectoryBundle(mode='video_only', states=[a, b])
    b['video_ms'] = 200; b['mode'] = 'rib_assisted'
    with pytest.raises(ValueError, match='Mode'):
        TrajectoryBundle(mode='video_only', states=[b])
    b['mode'] = 'video_only'
    b['players'][0].update(obs_status='predicted', identity_status='assigned', position=[10, 10], unknown_reason=None,
                           anchor_state_ids=['s1'], rule_version='r1')
    with pytest.raises(ValueError, match='real observation'):
        TrajectoryBundle(mode='video_only', states=[a, b])
    a['players'][0].update(obs_status='observed', identity_status='assigned', position=[10, 10], unknown_reason=None, detection_ids=['d1'])
    obs = {'obs_id': 'o1', 'asset_id': 'asset', 'round_uid': 'r1', 'video_ms': 100,
           'roi_px': [40, 40, 415, 415], 'view_valid': True, 'registration_version': 'test',
           'detections': [{'detection_id': 'd1', 'center_px': [10, 10], 'center_plot': [10, 10]}]}
    TrajectoryBundle(mode='video_only', states=[a, b], observations=[obs])
    with pytest.raises(ValueError, match='Duplicate observation'):
        TrajectoryBundle(mode='video_only', observations=[obs, obs])
    obs['view_valid'] = False
    with pytest.raises(ValueError, match='registration'):
        RawObservation.model_validate(obs)


def plan(tmp_path):
    sources = []
    for index, (mid, (split, name)) in enumerate(stage.MAPS.items()):
        media = tmp_path / f'v{index}.mp4'; media.write_bytes(f'video-{index}'.encode())
        sources.append({'map_id': mid, 'map_name': name, 'split': split, 'series_id': mid.split('-')[0],
                        'asset_id': f'asset{index}', 'source_video_id': f'v{index}', 'media_path': str(media),
                        'roi_px': [0, 0, 64, 64], 'prediction_exposed': True,
                        'registration_candidate': {'homography': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                        'rounds': [{'round_num': round_num, 'start_ms': i * 10000, 'end_ms': i * 10000 + 9000}
                                   for i, round_num in enumerate((2, 13, 17))]})
    return {'version': stage.VERSION, 'seed': 42, 'sources': sources,
            'holdout_audit': {'status': 'eligibility_unverified', 'predictions_read': False}}


@pytest.mark.parametrize('field', ['series_id', 'source_video_id', 'media_path'])
def test_cross_split_sources_and_copies_rejected(tmp_path, field):
    value = plan(tmp_path)
    value['sources'][1][field] = value['sources'][0][field]
    with pytest.raises(ValueError, match='Cross-split'):
        stage.audit_sources(value['sources'])


def test_sampling_fixed_and_changes_with_seed(tmp_path):
    s = plan(tmp_path)['sources'][0]
    first = stage.sample_requests(s)
    assert first == stage.sample_requests(s)
    assert first != stage.sample_requests(s, 43)
    assert Counter(r['kind'] for r in first) == {'frame': 50, 'clip': 10, 'landmark': 9}
    assert sum(r['pilot'] for r in first) == 12
    frames = [r for r in first if r['kind'] == 'frame']
    clips = [r for r in first if r['kind'] == 'clip']
    assert [r['review_group'] for r in frames[:10]] == ['blind'] * 10
    assert [r['review_group'] for r in frames[10:]] == ['assisted'] * 40
    assert [r['review_group'] for r in clips[:2]] == ['blind', 'blind']
    assert all(r['review_group'] == 'assisted' for r in clips[2:])
    assert all(r['review_group'] == 'blind_landmark' and r['training_use'] == 'permanently_excluded' for r in first if r['kind'] == 'landmark')
    covered = s['rounds'][0]
    s = dict(s, layout_invalid_ms=[(covered['start_ms'], covered['end_ms'])])
    inside = [r for r in stage.sample_requests(s) if r['kind'] == 'frame' and r['round_num'] == covered['round_num']]
    assert inside and all(covered['start_ms'] <= r['requested_ms'] < covered['end_ms'] for r in inside)
    assert all(any(r['start_ms'] <= x['requested_ms'] < r['end_ms'] for r in s['rounds']) for x in first)


from collections import Counter


def ten_windows(source):
    windows = []
    for i in range(10):
        rnd = source['rounds'][i % len(source['rounds'])]
        offset = ((i // len(source['rounds']) + 1) * (rnd['end_ms'] - rnd['start_ms'])) // 5
        t = rnd['start_ms'] + offset
        windows.append({'round_num': rnd['round_num'], 'start_ms': max(rnd['start_ms'], t - 100),
                        'end_ms': min(rnd['end_ms'], t + 100), 'selection_source': 'original_video',
                        'selection_evidence': 'watched the original source video'})
    return windows


def boundary_confirmation(value):
    return {'reviewer': 'boundary reviewer', 'reviewer_type': 'human',
            'reviewed_at': '2026-10-23T00:00:00Z',
            'sources': {
                s['map_id']: {
                    'rounds': [
                        {'round_num': r['round_num'], 'start_ms': r['start_ms'], 'end_ms': r['end_ms'],
                         'confirmed': True, 'selection_source': 'original_video',
                         'selection_evidence': 'watched the original source video for this round'}
                        for r in s['rounds']
                    ]
                }
                for s in value['sources']
            }}


def make_formal_plan(value):
    value = copy.deepcopy(value)
    for source in value['sources']:
        source['challenge_windows'] = ten_windows(source)
    value['boundary_confirmation'] = boundary_confirmation(value)
    value['formal_sampling'] = True
    return value


def fixture_acceptance_config():
    value = ORIGINAL_ACCEPTANCE_CONFIG()
    value['reference_sufficiency'] = {
        'status': 'synthetic_validation_only',
        'thresholds': {
            'min_scorable_centers_per_source': 1,
            'min_named_identities_per_source': 1,
            'min_life_state_decisions_per_source': 1,
        },
        'required_nonempty': ['scorable_centers', 'named_identities', 'life_state_decisions'],
    }
    return value


def approved_test_acceptance_config():
    value = ORIGINAL_ACCEPTANCE_CONFIG()
    value['reference_sufficiency']['thresholds'] = {
        'min_scorable_centers_per_source': 1,
        'min_named_identities_per_source': 1,
        'min_life_state_decisions_per_source': 1,
    }
    return value


def pending_acceptance_config():
    value = ORIGINAL_ACCEPTANCE_CONFIG()
    value['reference_sufficiency'] = {
        'status': 'pending_protocol_decision',
        'thresholds': None,
        'required_nonempty': ['scorable_centers', 'named_identities', 'life_state_decisions'],
    }
    return value


def prepared_batch(tmp_path, monkeypatch, config_factory):
    value = make_formal_plan(plan(tmp_path))
    monkeypatch.setattr(stage, 'acceptance_config', config_factory)
    # Decoder contract fixture: native times and distinct source pixels; never real labels.
    def decode(path, t, end):
        rng = np.random.default_rng(int(t * 1000) + (1 if path.name == 'v0.mp4' else 2))
        return t, rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    def clip(path, start, end, dest):
        dest.write_bytes(b'preview-fixture')
        return {'source_pts_ms': [start, end - 1], 'source_start_s': start / 1000, 'frame_times': [0, (end-start-1)/1000], 'preview_reencoded': True}
    monkeypatch.setattr(stage, 'decode_image', decode)
    monkeypatch.setattr(stage, 'export_clip', clip)
    root = stage.prepare(value, output=tmp_path / 'batches', inventory=False, formal=True)
    return root, value


@pytest.fixture
def batch(tmp_path, monkeypatch):
    return prepared_batch(tmp_path, monkeypatch, fixture_acceptance_config)


@pytest.fixture
def approved_batch(tmp_path, monkeypatch):
    return prepared_batch(tmp_path, monkeypatch, approved_test_acceptance_config)


def test_current_protocol_freezes_approved_reference_sufficiency():
    config = stage.acceptance_config()
    assert stage.VERSION == 'trajectory-stage0-5'
    assert config['version'] == config['protocol'] == stage.VERSION
    assert config['reference_sufficiency'] == {
        'status': 'approved',
        'thresholds': {
            'min_scorable_centers_per_source': 150,
            'min_named_identities_per_source': 100,
            'min_life_state_decisions_per_source': 100,
        },
        'required_nonempty': ['scorable_centers', 'named_identities', 'life_state_decisions'],
    }
    assert config['model_thresholds'] is None
    assert formal_verdict_allowed('trajectory-input-3')
    assert formal_verdict_allowed('trajectory-2')
    assert config['clip_review_required'] is False
    assert formal_verdict_allowed('trajectory-stage0-5')
    assert not formal_verdict_allowed('trajectory-stage0-4')
    assert not formal_verdict_allowed('trajectory-stage0-3')


def record(item, **overrides):
    return dict(id=item['id'], image_sha256=item['image_sha256'], status='negative', fully_checked=True,
                reviewer='test fixture', reviewer_type='human', reviewed_at='2026-10-21T00:00:00Z',
                note='fixture only', annotations=[], life_states=['unknown'] * 10, view_status='valid',
                review_seconds=12, **overrides)


def packet_for(root, kind='frame'):
    packets = [stage.read(p) for p in (root / 'review-packets').glob('*/packet.json')]
    return next(p for p in packets if p['kind'] == kind)


def send(root, packet, records):
    path = root / 'test-incoming.json'
    store.atomic_json(path, {'version': stage.VERSION, 'packet_id': packet['packet_id'], 'reviews': records})
    return stage.import_reviews(root, path)


def reviewed_item(item):
    r = record(item)
    if item['kind'] == 'frame':
        r.update(status='confirmed', life_states=['alive', *(['unknown'] * 9)])
        r['annotations'] = [{
            'class_name': 'player_icon', 'instance_id': 'fixture-center',
            'box': [25, 25, 40, 40], 'center_readable': True, 'center_px': [32, 32],
            'occlusion': 'none', 'player_slot': 1,
        }]
    elif item['kind'] == 'clip':
        r.update(status='confirmed', clip_fully_watched=True, scenario='crowded',
                 boundaries_checked_none_found=True, boundaries=[])
    elif item['kind'] == 'landmark':
        r.update(status='confirmed', independent_landmarks=True, landmark_role='scoring_only')
        r['annotations'] = [{'class_name': 'landmark', 'instance_id': str(i), 'box': [x-1, y-1, x+1, y+1],
                             'center_readable': True, 'center_px': [x, y], 'map_point': [x, y], 'occlusion': 'none'}
                            for i, (x, y) in enumerate([(5, 5), (30, 5), (55, 5), (5, 55), (30, 55), (55, 55)])]
    return r


def import_all_packets(root, *, skip_clips=False, review_factory=reviewed_item):
    seen_packets, seen_items = set(), set()
    while True:
        fresh = [p for p in (root / 'review-packets').glob('*/packet.json') if str(p) not in seen_packets]
        if not fresh:
            return
        for packet_path in fresh:
            seen_packets.add(str(packet_path))
            packet = stage.read(packet_path)
            if skip_clips and packet['kind'] == 'clip':
                continue
            records = [review_factory(item) for item in packet['images'] if item['id'] not in seen_items]
            if not records:
                continue
            send(root, packet, records)
            seen_items.update(item['id'] for item in records)


def import_complete_setup(root):
    manifest = stage.read(root / 'run-manifest.json')
    inputs = {}
    for source in manifest['sources']:
        inp = stage.draft_input(source)
        ev = {'asset_id': source['asset_id'], 'video_ms': 1, 'frame_ms': 16.7}
        inp.update(map_name=source['map_name'], roster_verified=True, roster_reviewer='fixture', roster_evidence=[ev])
        for i, player in enumerate(inp['roster']):
            player.update(name=f'fixture {i}', agent='omen')
        for rnd in inp['rounds']:
            rnd.update(verified=True, reviewer='fixture', reviewer_type='human', evidence=[ev])
        inputs[source['map_id']] = inp
    data = {'version': stage.VERSION, 'batch_id': root.name, 'reviewer': 'fixture', 'reviewer_type': 'human',
            'reviewed_at': '2026-10-21T01:00:00Z', 'inputs': inputs, 'skills': []}
    path = root / 'setup-test.json'
    store.atomic_json(path, data)
    stage.import_setup(root, path)


def test_prepare_resumes_without_predictions_and_freeze_refuses_pending(batch):
    root, value = batch
    packet = packet_for(root)
    assert all(not row['annotations'] and not row['reference_predictions_loaded'] and 'rib_cues' not in row for row in packet['images'])
    digest = stage.sha256(root / 'selection.json')
    assert stage.prepare(value, output=root.parent, inventory=False) == root
    assert stage.sha256(root / 'selection.json') == digest
    report = stage.report(root)
    assert report['software_checks_passed'] and not report['reference_complete'] and not report['stage0_complete']
    assert report['model_metrics'] == {} and report['model_thresholds'] is None
    assert all(not s['input_ready'] for s in report['sources'])
    with pytest.raises(ValueError, match='(?i)(incomplete|synthetic validation)'):
        stage.freeze(root)


def test_review_import_preserves_exposure_and_rejects_stale_and_drafts(batch):
    root, _ = batch; p = packet_for(root); item = p['images'][0]
    r = record(item); r.update(prediction_exposed=False, reference_predictions_loaded=True)
    send(root, p, [r]); saved = stage.read(root / 'reviews.json')['rows'][r['id']]
    assert saved['prediction_exposed'] and not saved['reference_predictions_loaded']
    send(root, p, [r])  # idempotent
    bad = dict(r, note='changed')
    with pytest.raises(ValueError, match='Stale'):
        send(root, p, [bad])
    with pytest.raises(ValueError, match='Drafts'):
        send(root, p, [dict(r, status='draft')])
    with pytest.raises(ValueError, match='human'):
        send(root, p, [dict(r, reviewer_type='assistant_visual_review')])


def test_modified_pixels_and_media_invalidate_batch(batch):
    root, value = batch; p = packet_for(root)
    image = root / p['images'][0]['image_path']; original = image.read_bytes(); image.write_bytes(b'bad')
    with pytest.raises(ValueError, match='pixels'):
        stage.verify_batch(root)
    image.write_bytes(original)
    Path(value['sources'][0]['media_path']).write_bytes(b'changed video')
    with pytest.raises(ValueError, match='media changed'):
        stage.verify_batch(root)


def test_challenge_review_is_not_single_frame_review(batch):
    root, _ = batch; p = packet_for(root, 'clip'); item = p['images'][0]
    config = stage.read(root / 'acceptance-config.json')
    r = record(item)
    with pytest.raises(ValueError, match='complete interval'):
        stage.validate_review(r, item, config)
    r.update(clip_fully_watched=True, scenario='ordinary', boundaries=[])
    with pytest.raises(ValueError, match='checked-none-found'):
        stage.validate_review(r, item, config)
    r['boundaries_checked_none_found'] = True
    send(root, p, [r])
    assert sum(s['difficult_clips_reviewed'] for s in stage.report(root)['sources']) == 0
    r['boundaries_checked_none_found'] = False
    r['boundaries'] = [{'kind': 'identity', 'earliest_ms': -1, 'latest_ms': 2, 'note': 'bad'}]
    with pytest.raises(ValueError, match='outside clip'):
        stage.validate_review(r, item, config)


def test_landmarks_require_independent_distributed_points(batch):
    root, _ = batch; p = packet_for(root, 'landmark'); item = p['images'][0]
    r = record(item); r.update(status='confirmed', independent_landmarks=True)
    points = [(5, 5), (30, 5), (55, 5), (5, 55), (30, 55), (55, 55)]
    r['annotations'] = [{'class_name': 'landmark', 'instance_id': str(i), 'box': [x-1,y-1,x+1,y+1],
                         'center_readable': True, 'center_px': [x,y], 'map_point': [x,y], 'occlusion': 'none'} for i,(x,y) in enumerate(points)]
    send(root, p, [r])
    report = stage.report(root)
    assert sum(s['independent_landmarks_scored'] for s in report['sources']) == 6
    assert stage.read(root / 'run-manifest.json')['sources'][0]['registration_candidate']['homography'] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    r['independent_landmarks'] = False
    config = stage.read(root / 'acceptance-config.json')
    with pytest.raises(ValueError, match='independent'):
        stage.validate_review(r, item, config)
    r['independent_landmarks'] = True
    r['fit_points'] = r['annotations']
    with pytest.raises(ValueError, match='fit points'):
        stage.validate_review(r, item, config)


def test_unknown_layout_not_negative_and_unknown_center_not_invented(batch):
    root, _ = batch; item = packet_for(root)['images'][0]; r = record(item)
    config = stage.read(root / 'acceptance-config.json')
    r['view_status'] = 'invalid'
    with pytest.raises(ValueError, match='layout'):
        stage.validate_review(r, item, config)
    r.update(status='uncertain', fully_checked=False)
    stage.validate_review(r, item, config)


def test_changed_source_plan_produces_new_batch_preserving_old(batch):
    root, value = batch
    old = stage.sha256(root / 'run-manifest.json')
    value = copy.deepcopy(value); value['seed'] = 99
    new = stage.prepare(value, output=root.parent, inventory=False)
    assert new != root
    assert stage.sha256(root / 'run-manifest.json') == old


def test_setup_import_and_pure_input_readiness(batch):
    root, _ = batch; manifest = stage.read(root / 'run-manifest.json')
    inputs = {s['map_id']: stage.draft_input(s) for s in manifest['sources']}
    data = {'version': stage.VERSION, 'batch_id': root.name, 'reviewer': 'fixture', 'reviewer_type': 'human',
            'reviewed_at': '2026-10-21T01:00:00Z', 'inputs': inputs, 'skills': []}
    path = root / 'setup-test.json'; store.atomic_json(path, data)
    stage.import_setup(root, path)
    with pytest.raises(ValueError, match='verification'):
        load_video_input(root / 'inputs' / '270-m1.json')
    bad = copy.deepcopy(data); bad['inputs']['270-m1']['rounds'][0]['spans'][0]['video_start_ms'] += 1
    store.atomic_json(path, bad)
    with pytest.raises(ValueError, match='outer boundaries'):
        stage.import_setup(root, path)


def test_completed_synthetic_reference_passes_counts_but_cannot_freeze(batch):
    root, _ = batch
    import_complete_setup(root)
    import_all_packets(root)
    quality = stage.read(root / 'quality.json')
    assert quality['software_checks_passed'] and quality['reference_complete']
    assert not quality['stage0_complete']
    assert quality['status'] == 'synthetic_validation_only'
    assert quality['validation_origin'] == 'synthetic_unit_test'
    assert quality['model_thresholds'] is None and quality['model_metrics'] == {}
    assert all(not repair['blocking'] for repair in quality['follow_up_repairs'])
    with pytest.raises(ValueError, match='Synthetic validation'):
        stage.freeze(root)


def test_test_approved_reference_verifies_and_freezes(approved_batch):
    root, _ = approved_batch
    import_complete_setup(root)
    import_all_packets(root)
    report = stage.report(root)
    assert report['software_checks_passed'] and report['reference_complete'] and report['stage0_complete']
    assert report['status'] == 'ready_for_stage1'
    assert report['reference_sufficiency'] == approved_test_acceptance_config()['reference_sufficiency']
    assert report['model_thresholds'] is None and report['model_metrics'] == {}
    frozen = stage.freeze(root)
    assert frozen['status'] == 'ready_for_stage1' and frozen['stage0_complete']
    snapshot = stage.read(Path(frozen['snapshot']) / 'reference.json')
    assert snapshot['quality']['status'] == 'ready_for_stage1'
    assert snapshot['acceptance_config']['reference_sufficiency']['status'] == 'approved'


def test_blind_frames_unlock_assisted_pages_without_clip_reviews(batch):
    root, _ = batch
    selection = stage.read(root / 'selection.json')['rows']
    packet = packet_for(root, 'frame')
    mid = packet['images'][0]['map_id']
    assert packet['review_group'] == 'blind'
    send(root, packet, [reviewed_item(item) for item in packet['images']])
    packets = [stage.read(p) for p in (root / 'review-packets').glob('*/packet.json')]
    assert any(p['kind'] == 'frame' and p['review_group'] == 'assisted'
               and p['images'][0]['map_id'] == mid for p in packets)
    saved = stage.read(root / 'reviews.json')['rows']
    assert not any(item['id'] in saved for item in selection if item['kind'] == 'clip')
    assert all(not row.get('proposals') for p in packets if p['review_group'] == 'blind'
               for row in p['images'])


def test_real_thresholds_allow_stage0_without_extra_clip_labels(tmp_path, monkeypatch):
    # Isolated decoder/annotation fixtures exercise the unchanged production thresholds.
    # No real batch or human evidence is created by this test.
    root, _ = prepared_batch(tmp_path, monkeypatch, ORIGINAL_ACCEPTANCE_CONFIG)
    import_complete_setup(root)

    def enough_frame_reference(item):
        result = reviewed_item(item)
        if item['kind'] == 'frame':
            base = result['annotations'][0]
            result['annotations'] = [dict(base, instance_id=f'fixture-{i}', player_slot=i + 1)
                                     for i in range(3)]
            result['life_states'] = ['alive', 'alive'] + ['unknown'] * 8
        return result

    import_all_packets(root, skip_clips=True, review_factory=enough_frame_reference)
    quality = stage.report(root)
    assert quality['stage0_complete'] and quality['reference_complete']
    assert quality['model_metrics'] == {} and quality['model_thresholds'] is None
    for source in quality['sources']:
        assert source['reviewed']['clip'] == source['required']['clip'] == 0
        assert source['required']['blind_clip'] == source['required']['assisted_clip'] == 0
        assert source['difficult_clips_reviewed'] == 0
        assert source['challenge_windows_selected'] == 10
        assert source['clip_review_status'] == 'deferred'
        assert source['annotation_counts']['scorable_centers'] == 150
        assert source['annotation_counts']['life_state_decisions'] == 100
    trajectory = quality['continuous_trajectory_evaluation']
    assert trajectory['status'] == 'not_evaluated' and not trajectory['required_for_stage0']
    assert all(value is None for value in trajectory['metrics'].values())
    frozen = stage.freeze(root)
    snapshot = stage.read(Path(frozen['snapshot']) / 'reference.json')
    assert snapshot['quality']['continuous_trajectory_evaluation'] == trajectory
    assert all('-clip-' not in item_id for item_id in snapshot['reviews']['rows'])

    # Removing one real required frame annotation still fails, despite clips being optional.
    reviews = stage.read(root / 'reviews.json')
    frame = next(value for key, value in reviews['rows'].items() if '-frame-' in key)
    frame['annotations'].pop()
    store.atomic_json(root / 'reviews.json', reviews)
    assert not stage.report(root)['reference_complete']
    with pytest.raises(ValueError, match='incomplete'):
        stage.freeze(root)


def test_fixture_only_on_disk_config_is_rejected_by_report_check_and_freeze(
        batch):
    root, _ = batch
    config = stage.read(root / 'acceptance-config.json')
    config['reference_sufficiency']['status'] = 'fixture_only'
    store.atomic_json(root / 'acceptance-config.json', config)
    manifest = stage.read(root / 'run-manifest.json')
    manifest['acceptance_config_sha256'] = store.digest(config)
    store.atomic_json(root / 'run-manifest.json', manifest)
    replacement = root.with_name(store.digest(manifest)[:20])
    root.rename(replacement)
    selection = stage.read(replacement / 'selection.json')
    selection['batch_id'] = replacement.name
    store.atomic_json(replacement / 'selection.json', selection)
    for operation in (stage.report, stage.check_batch, stage.freeze):
        with pytest.raises(ValueError, match='fixture_only'):
            operation(replacement)


def test_nonformal_candidate_is_rejected_by_report_check_and_freeze(batch, tmp_path):
    _, value = batch
    value = copy.deepcopy(value)
    value['formal_sampling'] = False
    root = stage.prepare(value, output=tmp_path / 'nonformal', inventory=False, formal=False)
    with pytest.raises(ValueError, match='formal_sampling'):
        stage.report(root)
    with pytest.raises(ValueError, match='formal_sampling'):
        stage.check_batch(root, media=True)
    with pytest.raises(ValueError, match='formal_sampling'):
        stage.freeze(root)


def test_formal_gate_rejects_manifest_flag_when_plan_evidence_is_missing(batch):
    root, _ = batch
    manifest = stage.read(root / 'run-manifest.json')
    plan = stage.read(root / 'source-plan.json')
    plan.pop('boundary_confirmation', None)
    for source in plan['sources']:
        source.pop('challenge_windows', None)
    store.atomic_json(root / 'source-plan.json', plan)
    with pytest.raises(ValueError, match='(?i)formal sampling gate failed'):
        stage.validate_formal_batch(root, manifest)


@pytest.mark.parametrize('mutation', ['evidence', 'whole_rewrite', 'window', 'source'])
def test_formal_gate_rejects_source_plan_rewrites_after_prepare(batch, mutation):
    root, _ = batch
    plan = stage.read(root / 'source-plan.json')
    if mutation == 'evidence':
        plan['sources'][0]['challenge_windows'][0]['selection_evidence'] += ' changed'
    elif mutation == 'whole_rewrite':
        plan = copy.deepcopy(plan)
        for source in plan['sources']:
            for clip in source['challenge_windows']:
                clip['selection_evidence'] = 'rewritten evidence'
            for row in plan['boundary_confirmation']['sources'][source['map_id']]['rounds']:
                row['selection_evidence'] = 'rewritten boundary evidence'
    elif mutation == 'window':
        plan['sources'][0]['challenge_windows'][0]['start_ms'] += 1
    elif mutation == 'source':
        plan['sources'][0]['asset_id'] += '-changed'
    store.atomic_json(root / 'source-plan.json', plan)
    manifest = stage.read(root / 'run-manifest.json')
    with pytest.raises(ValueError, match='source_plan_sha256'):
        stage.validate_formal_batch(root, manifest)
    for operation in (stage.report, stage.check_batch, stage.freeze):
        with pytest.raises(ValueError, match='source_plan_sha256'):
            operation(root)


def test_unreadable_centers_and_no_identity_cannot_complete_reference(approved_batch):
    root, _ = approved_batch
    import_all_packets(root)
    reviews = stage.read(root / 'reviews.json')
    for item_id, record in reviews['rows'].items():
        if '-frame-' in item_id:
            record['annotations'] = [{
                'class_name': 'player_icon', 'instance_id': 'unresolvable',
                'box': [25, 25, 40, 40], 'center_readable': False, 'center_px': None,
                'occlusion': 'none', 'player_slot': None,
            }]
    store.atomic_json(root / 'reviews.json', reviews)
    report = stage.report(root)
    source = report['sources'][0]
    assert source['annotation_counts']['unresolvable_centers'] > 0
    assert not source['reference_sufficiency']['nonempty_ok']
    assert not report['reference_complete'] and not report['stage0_complete']
    with pytest.raises(ValueError, match='incomplete'):
        stage.freeze(root)


def test_positive_sufficiency_excludes_uncertain_negative_unreadable_and_unknown(batch):
    root, _ = batch
    import_all_packets(root)
    before = next(s for s in stage.report(root)['sources'] if s['map_id'] == '270-m1')['annotation_counts']
    reviews = stage.read(root / 'reviews.json')
    frame_ids = sorted(item_id for item_id in reviews['rows'] if item_id.startswith('270-m1-frame-'))
    uncertain_id, negative_id, unreadable_id, unknown_life_id = frame_ids[:4]
    reviews['rows'][uncertain_id].update(
        status='uncertain', fully_checked=False, note='fixture uncertainty; not scorable')
    reviews['rows'][negative_id].update(
        status='negative', fully_checked=True, view_status='valid',
        annotations=[], life_states=['alive'] * 10, note='fixture negative item')
    reviews['rows'][unreadable_id].update(status='confirmed', life_states=['unknown'] * 10)
    reviews['rows'][unreadable_id]['annotations'] = [{
        'class_name': 'player_icon', 'instance_id': 'unreadable', 'box': [25, 25, 40, 40],
        'center_readable': False, 'center_px': None, 'occlusion': 'none', 'player_slot': None,
    }]
    reviews['rows'][unknown_life_id].update(status='confirmed', life_states=['unknown'] * 10)
    reviews['rows'][unknown_life_id]['annotations'] = [{
        'class_name': 'player_icon', 'instance_id': 'unknown-life', 'box': [25, 25, 40, 40],
        'center_readable': True, 'center_px': [32, 32], 'occlusion': 'none', 'player_slot': 1,
    }]
    store.atomic_json(root / 'reviews.json', reviews)
    after = next(s for s in stage.report(root)['sources'] if s['map_id'] == '270-m1')['annotation_counts']
    assert after['uncertain_items'] == before['uncertain_items'] + 1
    assert after['negative_items'] == before['negative_items'] + 1
    assert after['unresolvable_centers'] == before['unresolvable_centers'] + 1
    assert after['scorable_centers'] == before['scorable_centers'] - 3
    assert after['named_identities'] == before['named_identities'] - 3
    assert after['life_state_decisions'] == before['life_state_decisions'] - 4


def test_reference_sufficiency_is_counted_per_source(batch):
    root, _ = batch
    import_all_packets(root)
    reviews = stage.read(root / 'reviews.json')
    for item_id, record in reviews['rows'].items():
        if item_id.startswith('274-m2-frame-'):
            record.update(status='uncertain', fully_checked=False, note='fixture uncertainty only')
    store.atomic_json(root / 'reviews.json', reviews)
    report = stage.report(root)
    sources = {source['map_id']: source for source in report['sources']}
    assert sources['270-m1']['reference_sufficiency']['ready']
    assert sources['270-m1']['annotation_counts']['scorable_centers'] >= 1
    assert sources['274-m2']['annotation_counts']['scorable_centers'] == 0
    assert sources['274-m2']['annotation_counts']['named_identities'] == 0
    assert sources['274-m2']['annotation_counts']['life_state_decisions'] == 0
    assert not sources['274-m2']['reference_sufficiency']['ready']
    assert not report['reference_complete'] and not report['stage0_complete']


def test_uncertain_reference_is_not_counted_as_scorable(batch):
    root, _ = batch
    import_all_packets(root)
    initial = stage.report(root)
    target = initial['sources'][0]
    before = target['annotation_counts']
    reviews = stage.read(root / 'reviews.json')
    frame_id = next(item_id for item_id in reviews['rows'] if item_id.startswith(f'{target["map_id"]}-frame-'))
    reviews['rows'][frame_id].update(status='uncertain', fully_checked=False,
                                     note='fixture uncertainty; not scorable')
    store.atomic_json(root / 'reviews.json', reviews)
    after_report = stage.report(root)
    after = after_report['sources'][0]['annotation_counts']
    assert after['reviewed_frames'] == before['reviewed_frames'] - 1
    assert after['scorable_centers'] == before['scorable_centers'] - 1
    assert after['named_identities'] == before['named_identities'] - 1
    assert after['life_state_decisions'] == before['life_state_decisions'] - 1
    assert after['uncertain_items'] == 1
    assert not after_report['reference_complete']
    assert not after_report['stage0_complete']


def test_pending_real_sufficiency_thresholds_block_freeze(batch, tmp_path, monkeypatch):
    _, value = batch
    monkeypatch.setattr(stage, 'acceptance_config', pending_acceptance_config)
    root = stage.prepare(value, output=tmp_path / 'pending', inventory=False, formal=True)
    import_all_packets(root)
    report = stage.report(root)
    assert report['reference_sufficiency']['status'] == 'pending_protocol_decision'
    assert report['reference_sufficiency']['thresholds'] is None
    assert not report['reference_complete'] and not report['stage0_complete']
    with pytest.raises(ValueError, match='incomplete'):
        stage.freeze(root)


def test_ledger_unknown_end_and_revival_input_do_not_erase_death():
    value = video_input(); rnd = value['rounds'][0]
    ev = [{'asset_id': 'asset', 'video_ms': 100, 'frame_ms': 16.7}]
    rnd['ledger'] = [{'start_video_ms': 500, 'end_video_ms': None, 'reason': 'missing_video', 'evidence': ev}]
    rnd['life_changes'] = [dict(video_ms=t, player_uid='p0', life_state=s, life_segment_id=seg, evidence=ev)
                           for t,s,seg in [(100,'alive','l1'), (200,'dead',None), (300,'unknown',None), (400,'alive','l1')]]
    with pytest.raises(ValueError, match='Resurrection'):
        VideoInput.model_validate(value)
    rnd['life_changes'][-1]['life_segment_id'] = 'l2'
    assert VideoInput.model_validate(value).rounds[0].ledger[0].end_video_ms is None


def span(start, end, kind='live'):
    return {'video_start_ms': start, 'video_end_ms': end, 'kind': kind, 'source': 'manual_video'}


def round_input(spans, start=0, end=10000, **extra):
    data = video_input()
    data['schema_version'] = 'trajectory-input-3'
    rnd = data['rounds'][0]
    rnd.update(video_start_ms=start, video_end_ms=end, spans=spans, invalid_views=[], registration_interruptions=[])
    rnd.update(extra)
    return data


def test_omitted_53611_16_ms_is_unclassified_even_when_samples_could_miss_it():
    omission = 53611.16
    window = 200000.0
    value = VideoInput.model_validate(round_input([
        span(0, 100000), span(100000 + omission, window)], start=0, end=window, note='do not shrink the denominator'))
    status = classify_round_time(value.rounds[0])
    assert status['round_video_ms'] == window
    assert status['unclassified_ms'] == pytest.approx(omission)
    assert not status['ready']
    with pytest.raises(ValueError, match='unclassified_ms'):
        value.require_ready()
    missing = VideoInput.model_validate(round_input([
        span(0, 100000), span(100000, 100000 + omission, 'missing'), span(100000 + omission, window)], start=0, end=window))
    covered = classify_round_time(missing.rounds[0])
    assert covered['ready'] and covered['unclassified_ms'] == 0
    assert covered['video_ms_by_kind']['missing'] == pytest.approx(omission)
    assert covered['round_video_ms'] == window


def test_time_partition_rejects_shortened_overlap_and_keeps_overlay_out_of_video_time():
    shortened = VideoInput.model_validate(round_input([span(0, 9000)]))
    with pytest.raises(ValueError, match='shortened end'):
        shortened.require_ready()
    early = VideoInput.model_validate(round_input([span(50, 10000)]))
    with pytest.raises(ValueError, match='shortened start'):
        early.require_ready()
    with pytest.raises(ValueError, match='overlap'):
        VideoInput.model_validate(round_input([span(0, 6000), span(5999, 10000)]))
    adjacent = VideoInput.model_validate(round_input([span(0, 5000), span(5000 + 1e-6, 10000)]))
    assert classify_round_time(adjacent.rounds[0])['ready']
    with pytest.raises(ValueError, match='hole'):
        VideoInput.model_validate(round_input([span(0, 5000), span(5000 + 2e-6, 10000)])).require_ready()
    overlaid = round_input([span(0, 10000)], invalid_views=[{
        'start_video_ms': 0, 'end_video_ms': 2000, 'end_unknown': False, 'reason': 'invalid_view'}])
    status = classify_round_time(VideoInput.model_validate(overlaid).rounds[0])
    assert status['ready'] and status['video_ms_by_kind']['live'] == 10000
    assert status['layout_invalid_union_ms'] == 2000
    assert status['round_video_ms'] == status['video_ms_by_kind']['live']
    open_ended = round_input([span(0, 10000)], invalid_views=[{
        'start_video_ms': 8000, 'end_video_ms': None, 'end_unknown': True, 'reason': 'invalid_view'}])
    opened = classify_round_time(VideoInput.model_validate(open_ended).rounds[0])
    assert opened['layout_invalid_union_ms'] == 2000 and opened['layout_invalid_end_unknown']
    blocked = round_input([span(0, 5000)], registration_interruptions=[{
        'start_video_ms': 5000, 'end_video_ms': 10000, 'end_unknown': False, 'reason': 'registration_interruption'}])
    blocked_status = classify_round_time(VideoInput.model_validate(blocked).rounds[0])
    assert blocked_status['unclassified_ms'] == 5000 and blocked_status['registration_interruption_union_ms'] == 5000
    assert not blocked_status['ready']
    unknown_clock = classify_round_time(VideoInput.model_validate(round_input([span(0, 10000)])).rounds[0])
    assert unknown_clock['ready'] and unknown_clock['unmapped_action_ms'] == 10000 and unknown_clock['unclassified_ms'] == 0


def test_v1_stays_readable_and_cannot_take_a_v2_verdict():
    archived = VideoInput.model_validate(video_input())
    assert archived.schema_version == 'trajectory-input-1'
    assert not formal_verdict_allowed(archived.schema_version)
    previous = video_input()
    previous['schema_version'] = 'trajectory-input-2'
    previous['rounds'][0].update(video_start_ms=0, video_end_ms=10000)
    assert VideoInput.model_validate(previous).schema_version == 'trajectory-input-2'
    assert not formal_verdict_allowed('trajectory-input-2')
    assert formal_verdict_allowed('trajectory-input-3')
    holed = video_input()
    holed['rounds'][0]['spans'] = [span(0, 4000), span(9000, 10000)]
    migrated = migrate_video_input(VideoInput.model_validate(holed))
    assert migrated['schema_version'] == 'trajectory-input-3'
    assert len(migrated['rounds'][0]['spans']) == 2
    assert migrated['rounds'][0]['verified'] is False
    intact = migrate_video_input(VideoInput.model_validate(video_input()))
    assert intact['rounds'][0]['verified'] is True


def observed_player(frame, detection):
    frame['players'][0].update(obs_status='observed', identity_status='assigned', position=[10, 10],
                               unknown_reason=None, detection_ids=[detection])
    return frame


def predicted_player(frame, anchor):
    frame['players'][0].update(obs_status='predicted', identity_status='assigned', position=[12, 12],
                               unknown_reason=None, anchor_state_ids=[anchor], rule_version='rule')
    return frame


def observation(t, detection, asset='asset', round_uid='r1', obs_id='o1'):
    return {'obs_id': obs_id, 'asset_id': asset, 'round_uid': round_uid, 'video_ms': t,
            'roi_px': [0, 0, 64, 64], 'view_valid': True, 'registration_version': 'test',
            'detections': [{'detection_id': detection, 'center_px': [10, 10], 'center_plot': [10, 10]}]}


def context(uid='r1', asset='asset', end=1000, spans=None, **extra):
    return {'round_uid': uid, 'asset_id': asset, 'video_start_ms': 0, 'video_end_ms': end,
            'spans': spans or [span(0, end)], **extra}


def test_prediction_cannot_cross_invalid_pause_replay_missing_or_another_video():
    invalid = {'start_video_ms': 150, 'end_video_ms': 250, 'end_unknown': False, 'reason': 'invalid_view'}
    base_states = [observed_player(state(100, 's1'), 'd1'), predicted_player(state(300, 's2'), 's1')]
    clean = context()
    TrajectoryBundle(schema_version='trajectory-2', mode='video_only', rounds={'r1': clean},
                     states=base_states, observations=[observation(100, 'd1')])
    with pytest.raises(ValueError, match='Missing round context'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only', states=base_states,
                         observations=[observation(100, 'd1')])
    with pytest.raises(ValueError, match='invalid view'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only',
                         rounds={'r1': context(invalid_views=[invalid])}, states=base_states,
                         observations=[observation(100, 'd1')])
    future = [predicted_player(state(100, 's1'), 's2'), observed_player(state(300, 's2'), 'd1')]
    with pytest.raises(ValueError, match='invalid view'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only',
                         rounds={'r1': context(invalid_views=[invalid])}, states=future,
                         observations=[observation(300, 'd1')])
    for kind in ('pause', 'replay', 'missing'):
        spans = [span(0, 150), span(150, 250, kind), span(250, 1000)]
        with pytest.raises(ValueError, match='interruption'):
            TrajectoryBundle(schema_version='trajectory-2', mode='video_only',
                             rounds={'r1': context(spans=spans)}, states=base_states,
                             observations=[observation(100, 'd1')])
    registration = {'start_video_ms': 150, 'end_video_ms': 250, 'end_unknown': False, 'reason': 'registration_interruption'}
    with pytest.raises(ValueError, match='registration'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only',
                         rounds={'r1': context(registration_interruptions=[registration])}, states=base_states,
                         observations=[observation(100, 'd1')])
    other = context(uid='r2', asset='other', invalid_views=[invalid])
    TrajectoryBundle(schema_version='trajectory-2', mode='video_only', rounds={'r1': clean, 'r2': other},
                     states=base_states, observations=[observation(100, 'd1'), observation(100, 'd2', 'other', 'r2', 'o2')])
    with pytest.raises(ValueError, match='same video'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only', rounds={'r1': clean},
                         states=[observed_player(state(100, 's1'), 'd2'), predicted_player(state(300, 's2'), 's1')],
                         observations=[observation(100, 'd1'), observation(100, 'd2', 'other', 'r1', 'o2')])
    dead = state(200, 's2')
    dead['players'][0].update(life_state='dead', life_segment_id=None, obs_status=None, unknown_reason=None)
    revived = predicted_player(state(300, 's3'), 's1')
    revived['players'][0]['life_segment_id'] = 'life2'
    with pytest.raises(ValueError, match='same life'):
        TrajectoryBundle(schema_version='trajectory-2', mode='video_only', rounds={'r1': clean},
                         states=[observed_player(state(100, 's1'), 'd1'), dead, revived],
                         observations=[observation(100, 'd1')])
    # v1 remains readable, including a ledger the new interval check would reject, but it is not a v2 verdict.
    TrajectoryBundle(mode='video_only', states=base_states, observations=[observation(100, 'd1')],
                     ledger=[{'start_video_ms': 150, 'end_video_ms': 250, 'reason': 'invalid_view'}])
    assert not formal_verdict_allowed('trajectory-1')


def test_report_rejects_a_hole_that_avoids_every_sampled_frame(batch):
    root, _ = batch
    selection = stage.read(root / 'selection.json')
    manifest = stage.read(root / 'run-manifest.json')
    source = manifest['sources'][0]
    rnd = source['rounds'][0]
    times = sorted(row['video_ms'] for row in selection['rows']
                   if row['map_id'] == source['map_id'] and row['round_num'] == rnd['round_num'])
    cursor, gap = rnd['start_ms'], None
    for stamp in [*times, rnd['end_ms']]:
        if stamp - cursor > 1:
            gap = (cursor, stamp)
            break
        cursor = stamp
    assert gap
    lo, hi = gap[0] + 1e-3, gap[1] - 1e-3
    inputs = {}
    for src in manifest['sources']:
        doc = stage.draft_input(src)
        doc.update(map_name=src['map_name'], roster_verified=True, roster_reviewer='fixture',
                   roster_evidence=[{'asset_id': src['asset_id'], 'video_ms': 1, 'frame_ms': 16.7}])
        for i, player in enumerate(doc['roster']):
            player.update(name=f'fixture {i}', agent='omen')
        for item in doc['rounds']:
            item.update(verified=True, reviewer='fixture', reviewer_type='human',
                        evidence=[{'asset_id': src['asset_id'], 'video_ms': 1, 'frame_ms': 16.7}])
            if src['map_id'] == source['map_id'] and item['round_num'] == rnd['round_num']:
                item['spans'] = [span(rnd['start_ms'], lo), span(hi, rnd['end_ms'])]
        inputs[src['map_id']] = doc
    store.atomic_json(root / 'setup-reviewed.json', {'version': stage.VERSION, 'batch_id': root.name,
                       'reviewer': 'fixture', 'reviewer_type': 'human', 'reviewed_at': '2026-10-23T00:00:00Z', 'inputs': inputs})
    report = stage.report(root)
    covered = next(s for s in report['sources'] if s['map_id'] == source['map_id'])
    live = covered['time_coverage']['rounds'][0]
    assert all(any(part['kind'] == 'live' and part['video_start_ms'] <= row['video_ms'] < part['video_end_ms']
                   for part in next(item['spans'] for item in inputs[source['map_id']]['rounds'] if item['round_num'] == row['round_num']))
               for row in selection['rows'] if row['map_id'] == source['map_id'] and row['kind'] == 'frame')
    assert covered['time_coverage']['unclassified_ms'] == pytest.approx(hi - lo)
    assert not live['ready']
    assert not report['software_checks_passed'] and not report['stage0_complete']
    inputs[source['map_id']]['rounds'][0]['spans'] = [span(rnd['start_ms'], lo), span(lo, hi, 'missing'), span(hi, rnd['end_ms'])]
    store.atomic_json(root / 'setup-reviewed.json', {'version': stage.VERSION, 'batch_id': root.name,
                       'reviewer': 'fixture', 'reviewer_type': 'human', 'reviewed_at': '2026-10-23T00:00:01Z', 'inputs': inputs})
    explicit = stage.report(root)
    missing = next(s for s in explicit['sources'] if s['map_id'] == source['map_id'])['time_coverage']
    assert missing['unclassified_ms'] == 0
    assert missing['video_ms_by_kind']['missing'] == pytest.approx(hi - lo)
    assert explicit['software_checks_passed']
    assert not explicit['reference_complete'] and not explicit['stage0_complete']


def test_formal_sampling_refuses_unconfirmed_boundaries_without_creating_a_batch(tmp_path, monkeypatch):
    value = plan(tmp_path)
    out = tmp_path / 'formal'
    monkeypatch.setattr(stage, 'decode_image', lambda *a, **k: (_ for _ in ()).throw(AssertionError('decoded too early')))
    with pytest.raises(ValueError, match='unconfirmed'):
        stage.prepare(value, output=out, formal=True, inventory=False)
    assert not out.exists()
    value['boundary_confirmation'] = boundary_confirmation(value)
    with pytest.raises(ValueError, match='(?i)challenge windows'):
        stage.prepare(value, output=out, formal=True, inventory=False)
    assert not out.exists()


@pytest.mark.parametrize('field', ['reviewer', 'selection_evidence'])
@pytest.mark.parametrize('value', [123, ['watched'], {'text': 'watched'}])
def test_formal_sampling_rejects_non_string_boundary_confirmation_fields(field, value):
    source = {'map_id': '270-m1', 'rounds': [
        {'round_num': 2, 'start_ms': 108041, 'end_ms': 170239},
        {'round_num': 13, 'start_ms': 1686501, 'end_ms': 1757312},
        {'round_num': 17, 'start_ms': 2158039, 'end_ms': 2218950},
    ], 'challenge_windows': [
        {'round_num': 2, 'start_ms': 109000, 'end_ms': 110000,
         'selection_source': 'original_video', 'selection_evidence': 'watched'}
        for _ in range(10)
    ]}
    boundary = {'reviewer': 'reviewer', 'reviewer_type': 'human',
                'reviewed_at': '2026-10-23T00:00:00Z',
                'sources': {'270-m1': {'rounds': [
                    {'round_num': r['round_num'], 'start_ms': r['start_ms'],
                     'end_ms': r['end_ms'], 'confirmed': True,
                     'selection_source': 'original_video',
                     'selection_evidence': 'watched'}
                    for r in source['rounds']
                ]}}}
    if field == 'reviewer':
        boundary['reviewer'] = value
    else:
        boundary['sources']['270-m1']['rounds'][0]['selection_evidence'] = value
    with pytest.raises(ValueError, match='unconfirmed'):
        stage.validate_formal_sampling({'boundary_confirmation': boundary}, [source])


def test_formal_challenge_windows_accept_the_selector_v2_contract(tmp_path):
    value = make_formal_plan(plan(tmp_path))
    stage.validate_formal_sampling(value, value['sources'])
    assert all(set(clip) == {
        'round_num', 'start_ms', 'end_ms', 'selection_source', 'selection_evidence',
    } for source in value['sources'] for clip in source['challenge_windows'])
    assert all(type(clip[key]) is int for source in value['sources']
               for clip in source['challenge_windows'] for key in ('start_ms', 'end_ms'))


@pytest.mark.parametrize('mutation', [
    lambda clip: clip.update(start_ms=clip['start_ms'] + 0.5),
    lambda clip: clip.update(end_ms=float(clip['end_ms'])),
    lambda clip: clip.update(start_ms=True),
    lambda clip: clip.update(selector_version=2),
    lambda clip: clip.pop('selection_evidence'),
    lambda clip: clip.pop('start_ms'),
    lambda clip: clip.update(round_num=3),
    lambda clip: clip.update(start_ms=9999),
    lambda clip: clip.update(end_ms=10001),
    lambda clip: clip.update(start_ms=clip['end_ms'], end_ms=clip['start_ms']),
    lambda clip: clip.update(selection_source='rib_assisted'),
    lambda clip: clip.update(selection_evidence=''),
    lambda clip: clip.update(selection_evidence=123),
    lambda clip: clip.update(selection_evidence=['crowded']),
    lambda clip: clip.update(selection_evidence={'text': 'crowded'}),
])
def test_formal_challenge_windows_reject_selector_v2_contract_violations(tmp_path, mutation):
    value = make_formal_plan(plan(tmp_path))
    mutation(value['sources'][0]['challenge_windows'][0])
    with pytest.raises(ValueError, match='Challenge window'):
        stage.validate_formal_sampling(value, value['sources'])


def test_child_batch_reuses_media_and_records_parent_protocol(batch, monkeypatch):
    parent, value = batch
    child_plan = copy.deepcopy(value)
    selection = stage.read(parent / 'selection.json')
    for source in child_plan['sources']:
        clips = [r for r in selection['rows'] if r['map_id'] == source['map_id'] and r['kind'] == 'clip']
        source['challenge_windows'] = [{'round_num': r['round_num'], 'start_ms': r['start_ms'], 'end_ms': r['end_ms'],
                                        'selection_source': 'original_video',
                                        'selection_evidence': 'watched the original source video'} for r in clips]
    child_plan['boundary_confirmation'] = boundary_confirmation(child_plan)
    child_plan['parent_batch'] = str(parent)
    child_plan['formal_sampling'] = True

    def boom(*_args, **_kwargs):
        raise AssertionError('decoded instead of reusing')
    monkeypatch.setattr(stage, 'decode_image', boom)
    monkeypatch.setattr(stage, 'export_clip', boom)
    child = stage.prepare(child_plan, output=parent.parent, formal=True, inventory=False)
    manifest = stage.read(child / 'run-manifest.json')
    assert manifest['parent_batch_id'] == parent.name
    assert manifest['protocol'] == 'trajectory-stage0-5'
    assert manifest['code_sha256'] and manifest['asset_summary']
    assert manifest['source_plan_sha256'] == store.digest(stage.read(child / 'source-plan.json'))
    assert manifest['acceptance_config_sha256'] == store.digest(stage.read(child / 'acceptance-config.json'))
    reused = stage.read(child / 'selection.json')
    assert reused['groups_assigned_before_proposals'] and len(reused['reused_items']) == len(reused['rows'])
    source_bytes = Path(value['sources'][0]['media_path']).read_bytes()
    assert all(path.read_bytes() != source_bytes for path in child.rglob('*') if path.is_file())
    rows = [r for r in reused['rows'] if r['map_id'] == '270-m1' and r['kind'] == 'frame']
    assert [r['review_group'] for r in rows[:10]] == ['blind'] * 10
    digest = stage.sha256(child / 'selection.json')
    stage.propose(child, predict=lambda _image, **kwargs: [], frames_for=lambda _item: [])
    assert stage.sha256(child / 'selection.json') == digest
    assert not (child / 'reviews.json').exists()


def test_changed_boundaries_resample_and_proposals_cannot_verify(batch, monkeypatch, tmp_path):
    parent, value = batch
    child_plan = copy.deepcopy(value)
    child_plan['sources'][0]['rounds'][-1]['end_ms'] += 5000
    for source in child_plan['sources']:
        source['challenge_windows'] = ten_windows(source)
    child_plan['boundary_confirmation'] = boundary_confirmation(child_plan)
    child_plan['parent_batch'] = str(parent)
    calls = {'n': 0}

    def decode(path, t, end):
        calls['n'] += 1
        rng = np.random.default_rng(int(t * 1000) + (3 if path.name == 'v0.mp4' else 4))
        return t, rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)

    def clip(path, start, end, dest):
        dest.write_bytes(b'preview-fixture-resampled')
        return {'source_pts_ms': [start, min(end - 1, start + 200), min(end - 1, start + 400)],
                'source_start_s': start / 1000, 'frame_times': [0, .2, .4], 'preview_reencoded': True}
    monkeypatch.setattr(stage, 'decode_image', decode)
    monkeypatch.setattr(stage, 'export_clip', clip)
    child = stage.prepare(child_plan, output=parent.parent, formal=True, inventory=False)
    assert calls['n'] > 0
    seen = {}

    def predict(image, **kwargs):
        seen.update(kwargs)
        return [{'box': [1, 1, 8, 8], 'raw_class': 'Ally_Omen', 'score': 0.42}]

    def frames_for(item):
        return [(0, 'a'), (16, 'b'), (200, 'c'), (200, 'c'), (400, 'd')]
    before = (child / 'reviews.json').read_bytes() if (child / 'reviews.json').exists() else None
    result = stage.propose(child, predict=predict, frames_for=frames_for)
    assert result['status'] == 'proposal' and result['auto_verified'] is False
    assert seen == {'imgsz': 640, 'conf': 0.20, 'iou': 0.5, 'device': 0, 'verbose': False}
    assisted = next(r for r in stage.read(child / 'selection.json')['rows'] if r['review_group'] == 'assisted' and r['kind'] == 'clip')
    proposal = stage.read(child / 'proposals' / f'{assisted["id"]}.json')
    assert proposal['status'] == 'proposal' and proposal['model']['production_eligible'] is False
    assert [c['source_pts_ms'] for c in proposal['candidates']] == [0, 200, 400]
    assert {c['class_name'] for c in proposal['candidates']} == {'player_icon'}
    assert proposal['candidates'][0]['agent_hint'] == 'omen' and proposal['candidates'][0]['side_hint'] == 'ally'
    blind = next(r for r in stage.read(child / 'selection.json')['rows'] if r['review_group'] == 'blind')
    assert not (child / 'proposals' / f'{blind["id"]}.json').exists()
    after = (child / 'reviews.json').read_bytes() if (child / 'reviews.json').exists() else None
    assert after == before
    weights = tmp_path / 'weights.pt'
    weights.write_bytes(b'not-a-real-weight')
    captured = {}

    class Boxes:
        xyxy = np.array([[1.0, 1, 4, 4]])
        conf = np.array([0.2])
        cls = np.array([0])

    class Result:
        boxes = Boxes()
        names = {0: 'Enemy_Brimstione'}

    class Model:
        names = {0: 'Enemy_Brimstione'}

        def predict(self, image, **kwargs):
            captured.update(kwargs)
            return [Result()]

    config = {'weights': str(weights), 'model_sha256': stage.sha256(weights), 'production_eligible': False, 'role': 'external_player_icon_pilot'}
    rows = stage.predict_v7('image', model=Model(), config=config)
    assert captured == {'imgsz': 640, 'conf': 0.20, 'iou': 0.5, 'device': 0, 'verbose': False}
    assert stage.normalize_candidate(rows[0])['agent_hint'] == 'brimstone'
    assert stage.normalize_candidate(rows[0])['class_name'] == 'player_icon'
    original = stage.read(stage.V7_CANDIDATE)
    assert original['production_eligible'] is False


def test_blind_payloads_omit_assisted_fields_until_blind_import(batch):
    root, _ = batch
    packets = [stage.read(p) for p in (root / 'review-packets').glob('*/packet.json')]
    assert not any(p['review_group'] == 'assisted' for p in packets)
    blind = next(p for p in packets if p['kind'] == 'frame' and p['review_group'] == 'blind')
    forbidden = ('proposals', 'predictions', 'rib_cues', 'hud_cues', 'vlr_cues', 'identity_hints')
    assert all(key not in row for row in blind['images'] for key in forbidden)
    for packet in packets:
        if packet['review_group'] != 'blind':
            continue
        send(root, packet, [reviewed_item(item) for item in packet['images']])
    refreshed = [stage.read(p) for p in (root / 'review-packets').glob('*/packet.json')]
    assisted = next(p for p in refreshed if p['review_group'] == 'assisted' and p['kind'] == 'frame')
    assert all('proposals' in row and 'rib_cues' in row and 'hud_cues' in row and 'vlr_cues' in row and 'identity_hints' in row for row in assisted['images'])
    assert all(row['cue_role'] == 'clue_not_reference' and row['reference_predictions_loaded'] is False for row in assisted['images'])
    blind_again = next(p for p in refreshed if p['packet_id'] == blind['packet_id'])
    assert all(key not in row for row in blind_again['images'] for key in forbidden)


@pytest.mark.parametrize('previous_protocol', ['trajectory-stage0-3', 'trajectory-stage0-4'])
def test_legacy_batch_is_archive_read_only(tmp_path, previous_protocol):
    root = tmp_path / 'legacy'
    root.mkdir()
    store.atomic_json(root / 'run-manifest.json', {'version': 'trajectory-stage0-1', 'code_sha256': 'old', 'sources': []})
    quality = root / 'quality.json'
    quality.write_text('{"stage0_complete": false}\n', encoding='utf-8')
    before = quality.read_bytes()
    assert stage.archive_read(root)['archive_only']
    with pytest.raises(ValueError, match='archive-read'):
        stage.report(root)
    with pytest.raises(ValueError, match='archive-read'):
        stage.freeze(root)
    assert quality.read_bytes() == before
    assert not (root / 'snapshots').exists()

    previous = tmp_path / 'previous-protocol'
    previous.mkdir()
    store.atomic_json(previous / 'run-manifest.json', {
        'version': 'trajectory-stage0-2', 'protocol': 'trajectory-stage0-2',
        'code_sha256': stage.code_fingerprint(), 'sources': [],
    })
    assert stage.archive_read(previous)['archive_only']
    with pytest.raises(ValueError, match='archive-read'):
        stage.report(previous)
    with pytest.raises(ValueError, match='archive-read'):
        stage.check_batch(previous)
    with pytest.raises(ValueError, match='archive-read'):
        stage.freeze(previous)

    stage0_3 = tmp_path / previous_protocol
    stage0_3.mkdir()
    store.atomic_json(stage0_3 / 'run-manifest.json', {
        'version': previous_protocol, 'protocol': previous_protocol,
        'code_sha256': stage.code_fingerprint(), 'sources': [],
    })
    quality = stage0_3 / 'quality.json'
    quality.write_text('{"stage0_complete": true}\n', encoding='utf-8')
    before = quality.read_bytes()
    assert stage.archive_read(stage0_3)['archive_only']
    for operation in (stage.report, stage.check_batch, stage.freeze):
        with pytest.raises(ValueError, match='archive-read'):
            operation(stage0_3)
    assert quality.read_bytes() == before
    assert not (stage0_3 / 'snapshots').exists()

    parent = stage.DEFAULT_ROOT / '9a0743834e8c36624b2c'
    if parent.exists():
        targets = [parent / 'quality.json', parent / 'quality.md', parent / 'acceptance-config.json']
        hashes = {path: path.read_bytes() for path in targets}
        info = stage.archive_read(parent)
        assert info['archive_only'] and info['formal_acceptance'] is False
        with pytest.raises(ValueError, match='archive-read'):
            stage.report(parent)
        assert {path: path.read_bytes() for path in targets} == hashes


def test_skill_absence_requires_conditions_and_inventory_stays_explicit(batch):
    root, _ = batch
    manifest = stage.read(root / 'run-manifest.json')
    asset = manifest['sources'][0]['asset_id']
    row = {'id': '270-m1:omen:paranoia', 'map_id': '270-m1', 'agent': 'omen', 'ability_id': 'paranoia',
           'inventory_source': 'rib_roster_and_cast_identifiers_only', 'scope': 'observed_ids_not_exhaustive_kit',
           'status': 'unverified', 'visual_category': None, 'object_category': None, 'geometry_kind': None,
           'display_conditions': [], 'minimap_observed': None, 'minimap_observation_conditions': [],
           'ability_type': None, 'caster': None, 'shape_identifiable': None, 'ability_identifiable': None,
           'owner_identifiable': None, 'active_identifiable': None, 'visible_boundary': None,
           'active_boundary': None, 'disappear_boundary': None, 'missing_evidence': list(stage.SKILL_MISSING), 'evidence': []}
    store.atomic_json(root / 'skill-inventory.json', {'version': stage.VERSION, 'input_for_video_only': False, 'rows': [row]})
    claimed = dict(row, status='reviewed', minimap_observed=False, visual_category='no_observed_minimap_effect',
                   minimap_observation_conditions=['not seen in these six rounds'], display_conditions=['watched'],
                   evidence=[{'asset_id': asset, 'video_ms': 1, 'frame_ms': 16.7}])
    payload = {'version': stage.VERSION, 'batch_id': root.name, 'mode': 'skills', 'reviewer': 'fixture',
               'reviewer_type': 'human', 'reviewed_at': '2026-10-23T00:00:00Z', 'skills': [claimed]}
    path = root / 'skills.json'
    store.atomic_json(path, payload)
    with pytest.raises(ValueError, match='six rounds'):
        stage.import_skills(root, path)
    claimed['minimap_observed'] = None
    claimed['visual_category'] = None
    claimed['minimap_observation_conditions'] = []
    claimed['missing_evidence'] = []
    claimed['status'] = 'unverified'
    store.atomic_json(path, payload)
    with pytest.raises(ValueError, match='missing'):
        stage.import_skills(root, path)
    inventory = stage.skill_inventory(manifest['sources'])
    assert len(inventory['rows']) == 46
    assert all(item['status'] == 'unverified' and item['missing_evidence'] and item['minimap_observed'] is None for item in inventory['rows'])


def test_conversation_roster_confirmation_is_bound_without_frame_evidence(tmp_path):
    source = {
        'map_id': 'fixture-map', 'source_video_id': 'fixture-video',
        'asset_id': 'fixture-asset', 'map_name': 'split',
        'rounds': [{'round_num': 2, 'start_ms': 1000, 'end_ms': 2000}],
    }
    doc = stage.draft_input(source)
    doc['map_name'] = source['map_name']
    evidence = {'asset_id': source['asset_id'], 'video_ms': 1000, 'frame_ms': 16.7}
    for player in doc['roster']:
        player.update(name=f'player-{player["player_uid"]}', agent='omen')
    doc['rounds'][0].update(
        verified=True, reviewer='original reviewer', reviewer_type='human', evidence=[evidence],
    )
    review_path = tmp_path / 'original-review.json'
    review = {
        'version': stage.VERSION, 'mode': 'video_input', 'batch_id': 'draft-setup',
        'reviewer': 'original reviewer', 'reviewer_type': 'human',
        'reviewed_at': '2026-10-24T06:31:01.198Z', 'inputs': {'fixture-map': doc}, 'skills': [],
    }
    store.atomic_json(review_path, review)
    confirmation_path = tmp_path / 'roster-confirmation.json'
    confirmation = {
        'source': 'user_message_in_current_conversation',
        'statement': 'The roster was checked; only the checkbox was missed.',
        'recorded_on_local_date': '2026-10-24', 'timezone': 'Asia/Shanghai',
        'applies_to': ['fixture-map'], 'source_review_sha256': stage.sha256(review_path),
        'status': 'human_roster_confirmation_received',
        'video_frame_evidence_added': False,
        'note': 'Separate conversational confirmation; no frame annotation was created.',
    }
    store.atomic_json(confirmation_path, confirmation)
    output = tmp_path / 'derived'
    result = stage.apply_conversation_roster_confirmation(
        review_path, confirmation_path, output, map_ids=['fixture-map'],
    )
    rendered = stage.read(output / 'fixture-map.json')
    assert result['video_frame_evidence_added'] is False
    assert rendered['schema_version'] == 'trajectory-input-3'
    assert rendered['roster_verified'] is False
    assert rendered['roster_reviewer'] is None
    assert rendered['roster_evidence'] == []
    assert rendered['roster_confirmation']['status'] == 'human_roster_confirmation_received'
    VideoInput.model_validate(rendered).require_ready()

    mutations = [
        {'source_review_sha256': '0' * 64},
        {'source': 'assistant_inference'},
        {'statement': ''},
    ]
    for mutation in mutations:
        invalid = copy.deepcopy(confirmation)
        invalid.update(mutation)
        store.atomic_json(confirmation_path, invalid)
        with pytest.raises(ValueError):
            stage.apply_conversation_roster_confirmation(
                review_path, confirmation_path, output / 'invalid', map_ids=['fixture-map'],
            )
    store.atomic_json(confirmation_path, confirmation)
    with pytest.raises(ValueError, match='map scope'):
        stage.apply_conversation_roster_confirmation(
            review_path, confirmation_path, output / 'invalid-map', map_ids=['other-map'],
        )


SPLIT_NAMES = ['Asuna', 'Cryocells', 'Timotino', 'bang', 'vora', 'Jackk', 'FireBallOps', 'OXY', 'v1c', 'Zellsis']
HAVEN_NAMES = ['lukxo', 'tkzin', 'DaviH', 'erde', 'Darker', 'bang', 'vora', 'Cryocells', 'Timotino', 'Asuna']
CANDIDATE_WINDOWS = {
    '270-m1': {2: (105007.9, 185052.9), 13: (1691008.98, 1757313), 17: (2159009.85, 2220227.85)},
    '274-m2': {2: (2622005.72, 2679080.7), 13: (3948013.73, 3992397.7), 17: (4324006.02, 4383272.0)},
}


def _keys(value):
    found = set()
    if isinstance(value, dict):
        found.update(value)
        for item in value.values():
            found.update(_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_keys(item))
    return found


def _blank_source(map_name='split'):
    return {'asset_id': 'asset', 'source_video_id': 'vid', 'map_id': '270-m1', 'map_name': map_name,
            'rounds': [{'round_num': 2, 'start_ms': 0, 'end_ms': 10000}]}


def test_fixture_map_id_does_not_inherit_vlr_names():
    doc = stage.draft_input(_blank_source())
    assert doc['roster_prefill'] is None
    assert doc['roster_verified'] is False
    assert all(p['name'] is None and p['agent'] is None for p in doc['roster'])
    assert all(not rnd['verified'] for rnd in doc['rounds'])


def test_vlr_prefill_provenance_is_not_verification():
    split = stage.load_vlr_prefill('270-m1')
    haven = stage.load_vlr_prefill('274-m2')
    assert [p['name'] for p in split['roster']] == SPLIT_NAMES
    assert [p['agent'] for p in split['roster']] == ['phoenix', 'viper', 'neon', 'omen', 'fade', 'skye', 'cypher', 'neon', 'omen', 'viper']
    assert split['teams'] == ['100 Thieves', 'Cloud9'] and split['map_name'] == 'split'
    assert [p['name'] for p in haven['roster']] == HAVEN_NAMES
    assert [p['agent'] for p in haven['roster']] == ['chamber', 'neon', 'sova', 'phoenix', 'omen', 'omen', 'sova', 'cypher', 'neon', 'phoenix']
    assert haven['teams'] == ['LOUD', '100 Thieves'] and haven['map_name'] == 'haven'
    for row in [*split['roster'], *haven['roster']]:
        assert set(row) == {'name', 'agent', 'team_name'}
    assert split['source'] == 'vlr' and split['status'] == 'awaiting_video_glance' and 'VLR' in split['note']
    assert split['missing_fields'] == [] and haven['missing_fields'] == []
    poisoned = copy.deepcopy(split)
    poisoned['roster'][0]['health'] = 100
    poisoned['roster'][0]['position'] = [1, 2]
    poisoned['life_state'] = 'alive'
    doc = stage.draft_input(_blank_source(), prefill=poisoned)
    assert doc['roster_verified'] is False and doc['roster_reviewer'] is None and doc['roster_evidence'] == []
    assert all(not rnd['verified'] and rnd['life_changes'] == [] for rnd in doc['rounds'])
    assert [p['name'] for p in doc['roster']] == SPLIT_NAMES
    assert doc['roster'][0]['team_uid'].endswith('team1') and doc['roster'][5]['team_uid'].endswith('team2')
    assert doc['roster_prefill']['source'] == 'vlr' and doc['roster_prefill']['status'] == 'awaiting_video_glance'
    assert 'VLR' in doc['roster_prefill']['note'] and '录像' in doc['roster_prefill']['note']
    assert {'health', 'armor', 'position', 'life_state', 'rib_player_id', 'rib_team'}.isdisjoint(_keys(doc))
    assert all(span['source'] == 'manual_video' for rnd in doc['rounds'] for span in rnd['spans'])
    value = VideoInput.model_validate(doc)
    with pytest.raises(ValueError, match='human verification'):
        value.require_ready()
    forged = copy.deepcopy(doc)
    forged.update(roster_verified=True, roster_reviewer='someone',
                  roster_evidence=[{'asset_id': 'asset', 'video_ms': 1, 'frame_ms': 16.7}])
    with pytest.raises(ValueError, match='does not count'):
        VideoInput.model_validate(forged)
    glanced = copy.deepcopy(doc)
    glanced['roster_prefill']['status'] = 'video_glance_recorded'
    with pytest.raises(ValueError, match='human roster check'):
        VideoInput.model_validate(glanced)


def test_vlr_prefill_leaves_missing_fields_blank_and_cover_still_gates_ready():
    prefill = stage.load_vlr_prefill('274-m2')
    prefill['roster'][2]['agent'] = None
    doc = stage.draft_input(_blank_source('haven'), prefill=prefill)
    assert doc['roster'][2]['name'] == 'DaviH' and doc['roster'][2]['agent'] is None
    assert 'roster[2].agent' in doc['roster_prefill']['missing_fields']
    assert doc['roster_verified'] is False
    evidence = [{'asset_id': 'asset', 'video_ms': 1, 'frame_ms': 16.7}]
    doc.update(roster_verified=True, roster_reviewer='reviewer', roster_evidence=evidence)
    doc['roster_prefill']['status'] = 'video_glance_recorded'
    doc['roster'][2]['agent'] = 'sova'
    for rnd in doc['rounds']:
        rnd.update(verified=True, reviewer='reviewer', reviewer_type='human', evidence=evidence)
    ready = VideoInput.model_validate(doc)
    assert ready.require_ready().roster_prefill.status == 'video_glance_recorded'
    holed = copy.deepcopy(doc)
    holed['rounds'][0]['spans'] = [span(0, 4000), span(9000, 10000)]
    with pytest.raises(ValueError, match='unclassified_ms'):
        VideoInput.model_validate(holed).require_ready()


def _embedded_setup(html):
    payload = html.split('const data=', 1)[1].split(',key=', 1)[0]
    return json.loads(payload)


def test_draft_setup_page_prefills_candidate_windows_outside_the_archive(tmp_path):
    archive = stage.DEFAULT_ROOT / '9a0743834e8c36624b2c'
    protected = [archive / name for name in ('quality.json', 'selection.json', 'run-manifest.json')]
    before = {path: path.read_bytes() for path in protected if path.exists()}
    with pytest.raises(ValueError, match='archived'):
        stage.write_draft_setup(output=archive)
    plan = stage.source_plan()
    for source in plan['sources']:
        expected = stage.REAL_VLR_SOURCES[source['map_id']]
        assert source['source_video_id'] == expected['source_video_id']
        assert source['asset_id'] == expected['asset_id']
    root = stage.write_draft_setup(output=tmp_path / 'draft-setup')
    assert root.name == 'draft-setup'
    assert not (root / 'quality.json').exists() and not (root / 'run-manifest.json').exists() and not (root / 'selection.json').exists()
    html = (root / 'setup.html').read_text(encoding='utf-8')
    for label in ('跳到本回合', '播放头设为开始', '播放头设为结束', '在播放头拆分', '记录当前播放头的生命变化', '人工确认'):
        assert label in html
    data = _embedded_setup(html)
    assert data['draft_only'] is True and data['formal_acceptance'] is False and data['stage0_complete'] is False
    assert data['batch_id'] == 'draft-setup' and data['batch_id'] != archive.name
    assert {'health', 'armor', 'position', 'life_state', 'rib_player_id'}.isdisjoint(_keys(data['inputs']))
    for source in plan['sources']:
        doc = data['inputs'][source['map_id']]
        assert doc['roster_verified'] is False
        assert doc['roster_prefill']['source'] == 'vlr' and doc['roster_prefill']['status'] == 'awaiting_video_glance'
        assert 'VLR' in doc['roster_prefill']['note']
        assert all(p['name'] and p['agent'] for p in doc['roster'])
        assert [rnd['round_num'] for rnd in doc['rounds']] == [2, 13, 17]
        for rnd, expected in zip(doc['rounds'], source['rounds']):
            assert rnd['verified'] is False and rnd['life_changes'] == []
            assert rnd['video_start_ms'] == expected['start_ms'] and rnd['video_end_ms'] == expected['end_ms']
            assert rnd['spans'][0]['video_start_ms'] == expected['start_ms']
            assert rnd['spans'][0]['video_end_ms'] == expected['end_ms']
            assert rnd['spans'][0]['kind'] == 'live' and rnd['spans'][0]['source'] == 'manual_video'
            lo, hi = CANDIDATE_WINDOWS[source['map_id']][rnd['round_num']]
            assert rnd['video_start_ms'] == pytest.approx(lo, abs=0.05)
            assert rnd['video_end_ms'] == pytest.approx(hi, abs=0.05)
    assert [p['name'] for p in data['inputs']['270-m1']['roster']] == SPLIT_NAMES
    assert [p['name'] for p in data['inputs']['274-m2']['roster']] == HAVEN_NAMES
    assert any('lp-IlWP2raQ' in s['video_url'] for s in data['sources'])
    assert any('wxLBIUFxLTg' in s['video_url'] for s in data['sources'])
    assert {path: path.read_bytes() for path in before} == before


def test_draft_setup_playhead_controls_prefill_names_and_do_not_self_verify(tmp_path):
    playwright = pytest.importorskip('playwright.sync_api')
    root = stage.write_draft_setup(output=tmp_path / 'draft-setup')
    errors = []
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 900})
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        page.goto((root / 'setup.html').as_uri(), wait_until='load')
        assert not errors
        assert page.evaluate('''() => Object.values(state.inputs).every(x =>
            !x.roster_verified && x.rounds.every(r => !r.verified) &&
            x.roster_prefill.source==="vlr" && x.roster_prefill.status==="awaiting_video_glance")''')
        assert page.evaluate('''() => [...document.querySelectorAll("input.name")].filter(el => el.value==="Asuna").length''') == 2
        assert page.evaluate('''() => [...document.querySelectorAll("input")].some(el => el.value==="split")
            && [...document.querySelectorAll("input")].some(el => el.value==="haven")''')
        assert page.locator('[data-edge=jump]').count() == 6
        assert page.locator('[data-edge=start]').count() == 6
        assert page.locator('[data-edge=end]').count() == 6
        assert page.locator('[data-edge=split]').count() == 6
        assert page.locator('[data-edge=life-add]').count() == 6
        assert page.locator('[data-role=roster-verified]').count() == 2
        assert page.evaluate('![...document.querySelectorAll("[data-role=roster-verified],[data-role=round-verified]")].some(el => el.checked)')
        assert page.evaluate('document.querySelectorAll("#sources table input[type=number]").length') == 0
        assert page.evaluate('stage0.formatClock(105007.9)==="1:45" && stage0.formatClock(3948013.7333333334)==="1:05:48"')
        assert page.get_by_text('1:45', exact=True).count() >= 1
        assert page.get_by_text('43:42', exact=True).count() >= 1
        srcs = page.eval_on_selector_all('video', 'els => els.map(v => v.getAttribute("src"))')
        assert any('lp-IlWP2raQ' in src for src in srcs) and any('wxLBIUFxLTg' in src for src in srcs)
        page.evaluate('''() => { document.querySelector('video[data-map="270-m1"]')._playheadOverrideMs = 150000 }''')
        page.locator('[data-source="270-m1"] [data-role=advanced-round]').first.locator('summary').first.click()
        page.locator('button[data-map="270-m1"][data-round="2"][data-span="0"][data-edge="split"]').click()
        split = page.evaluate('''() => {
          const rnd = state.inputs["270-m1"].rounds.find(r => r.round_num===2);
          return {n: rnd.spans.length, start: rnd.spans[0].video_start_ms, left: rnd.spans[0].video_end_ms,
                  right: rnd.spans[1].video_start_ms, rightEnd: rnd.spans[1].video_end_ms,
                  windowEnd: rnd.video_end_ms, verified: rnd.verified};
        }''')
        assert split['n'] == 2 and split['verified'] is False
        assert split['left'] == 150000 and split['right'] == 150000
        assert split['rightEnd'] == split['windowEnd'] and split['start'] < split['left']
        page.evaluate('''() => { document.querySelector('video[data-map="270-m1"]')._playheadOverrideMs = 180000 }''')
        page.locator('button[data-map="270-m1"][data-round="2"][data-span="1"][data-edge="end"]').click()
        ended = page.evaluate('''() => {
          const rnd = state.inputs["270-m1"].rounds.find(r => r.round_num===2);
          return {start: rnd.spans[1].video_start_ms, end: rnd.spans[1].video_end_ms, windowEnd: rnd.video_end_ms, verified: rnd.verified};
        }''')
        assert ended == {'start': 150000, 'end': 180000, 'windowEnd': 180000, 'verified': False}
        page.locator('[data-role=span-kind][data-map="270-m1"][data-round="2"][data-span="0"]').select_option('pause')
        assert page.evaluate('state.inputs["270-m1"].rounds.find(r => r.round_num===2).spans[0].kind') == 'pause'
        page.locator('#draft-tools > summary').click()
        page.locator('#export').click()
        assert '核验者' in page.locator('#status').inner_text()
        page.locator('#reviewer').fill('浏览检查')
        page.locator('#reviewer').press('Tab')
        page.locator('#export').click()
        assert '人工确认' in page.locator('#status').inner_text()
        assert page.evaluate('!state.inputs["270-m1"].roster_verified && state.inputs["270-m1"].rounds.every(r => !r.verified)')
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        browser.close()
    assert not errors
