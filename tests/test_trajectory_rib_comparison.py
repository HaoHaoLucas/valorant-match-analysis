import copy
import json
import sys

import pytest

from src.vod_enrichment.trajectory_rib_comparison import (
    compare, fixed_bindings, interpolated_snapshot, nearest_index, main, replay_index,
)


def data():
    roster = [dict(player_uid=f'p{i}', name=f'Name{i}', agent='omen', team_uid='a' if i < 5 else 'b') for i in range(10)]
    replay = dict(map='test', bounds=dict(min=dict(x=0, y=0), max=dict(x=100, y=100)),
        roster={str(i): dict(name=f'name{i}', team='A' if i < 5 else 'B') for i in range(10)},
        agents={str(i): 'omen' for i in range(10)})
    frames, events = [], []
    for t in (1000, 2000, 3000, 4000):
        players = [dict(player_uid=f'p{i}', position=[10.+i*8, 20.], position_source='tracked',
                        life_state='alive', identity_status='assigned') for i in range(10)]
        frames.append(dict(round_uid='r', video_ms=t, view_valid=True,
                           validity=dict(layout_valid=True, registration_valid=True), players=players))
        events.extend(dict(t=t+10000, type='snapshot', actorId=str(i), pos=dict(x=10.+i*8, y=20.)) for i in range(10))
    rnd = dict(freezetimeEndT=10000, durationMs=15000, events=events, playerStates={})
    alignment = dict(segments=[dict(video_start_ms=0, video_end_ms=5000,
        action_start_ms=0, action_end_ms=5000, error_ms=1500, kind='live')])
    doc = dict(roster=roster, frames=frames)
    return doc, copy.deepcopy(doc), replay, rnd, alignment


def test_exact_round_relative_snapshots_and_fixed_case_insensitive_binding():
    args = data()
    original = copy.deepcopy(args)
    r = compare(*args)
    assert args == original
    assert r['summary']['after']['scored'] == 40
    assert r['summary']['after']['mean'] == pytest.approx(0)
    assert r['bindings']['p0'] == '0'


@pytest.mark.parametrize('bad', ['agent', 'name', 'team', 'duplicate'])
def test_ambiguous_or_conflicting_roster_fails_instead_of_nearest_position_matching(bad):
    before, _, replay, _, _ = data()
    if bad == 'agent': before['roster'][0]['agent'] = 'viper'
    if bad == 'name': before['roster'][0]['name'] = 'unknown'
    if bad == 'team': before['roster'][0]['team_uid'] = 'b'
    if bad == 'duplicate': before['roster'][1]['name'] = 'name0'
    with pytest.raises(ValueError): fixed_bindings(before['roster'], replay)


def test_missing_invalid_and_prior_are_reported_without_denominator_shrink():
    before, after, replay, rnd, align = data()
    after['frames'][0]['players'][0].update(position=None, position_source=None)
    after['frames'][1]['view_valid'] = False
    after['frames'][2]['players'][0].update(position=[99., 99.], position_source='prior_only')
    r = compare(before, after, replay, rnd, align)
    assert r['summary']['after']['reference_snapshots'] == 40
    assert r['summary']['after']['scored'] == 29
    assert any(s['source'] == 'prior_only' and s['after']['maximum'] > 90 for s in r['summary']['per_source'])


def test_true_coordinate_swap_remains_error_and_only_flags_suspicion():
    before, after, replay, rnd, align = data()
    for frame in after['frames']:
        a, b = frame['players'][:2]
        a['position'], b['position'] = b['position'], a['position']
    r = compare(before, after, replay, rnd, align)
    assert r['summary']['after']['mean'] == pytest.approx(1.6)
    assert len(r['summary']['suspected_identity_runs']) == 2
    assert all(run['status'].startswith('suspected_only') for run in r['summary']['suspected_identity_runs'])


def test_round_clock_freeze_and_native_frame_tolerance_do_not_interpolate_video():
    args = data()
    assert compare(*args, shift_ms=100)['summary']['after']['missing'] == 40
    assert nearest_index([10., 20.], 16.) == 1
    assert nearest_index([10., 20.], 100.) is None


def test_dead_rib_snapshots_are_not_alive_position_references():
    before, after, replay, rnd, align = data()
    rnd['events'].append(dict(type='kill', t=12000, targetId='0'))
    r = compare(before, after, replay, rnd, align)
    assert r['summary']['after']['reference_snapshots'] == 37


def test_alternative_interpolation_has_no_extrapolation_or_long_gap_bridge():
    assert interpolated_snapshot([(0, [0, 0]), (1000, [10, 10])], 500, lambda start, end: True) == [5, 5]
    assert interpolated_snapshot([(0, [0, 0]), (3000, [10, 10])], 500, lambda start, end: True) is None
    assert interpolated_snapshot([(0, [0, 0]), (1000, [10, 10])], 1500, lambda start, end: True) is None
    assert interpolated_snapshot([(0, [0, 0]), (1000, [10, 10])], 500, lambda start, end: False) is None


def test_alternative_does_not_bridge_death_and_revival_between_snapshots():
    _, _, replay, rnd, _ = data()
    rnd['events'].append(dict(type='kill', targetId='0', t=11200))
    rnd['playerStates']['0'] = [dict(t=11400, alive=True)]
    snapshots, alive = replay_index(replay, rnd)
    for t in (1100, 1300, 1700):
        assert interpolated_snapshot(snapshots['0'], t, lambda a, b: alive('0', a, b)) is None
    assert interpolated_snapshot(snapshots['0'], 2000, lambda a, b: alive('0', a, b)) == [10, 20]


@pytest.mark.parametrize('mismatch', [None, 'asset', 'round', 'map', 'video', 'replay', 'agent'])
def test_cli_publishes_only_a_complete_matching_round(tmp_path, monkeypatch, mismatch):
    before, after, replay, rnd, alignment = data()
    for bundle in (before, after):
        bundle.update(map_uid='270-m1', asset_id='asset')
        for frame in bundle['frames']:
            frame['round_uid'] = 'video-my-video-test-r013'
    if mismatch is None:
        alignment['segments'] = [
            dict(video_start_ms=a, video_end_ms=b, action_start_ms=c, action_end_ms=d,
                 kind=kind, error_ms=1500)
            for a, b, c, d, kind in [(0, 2000, 0, 2000, 'live'), (2000, 2200, 2000, 2000, 'pause'),
                                     (2200, 5000, 2000, 4540, 'live')]]
    config = dict(map_id='270-m1', video=dict(asset_id='asset', video_id='my-video'),
                  rounds=[dict(alignment, round_num=13)])
    if mismatch == 'asset':
        after['asset_id'] = 'other'
    elif mismatch == 'round':
        for bundle in (before, after):
            for frame in bundle['frames']:
                frame['round_uid'] = 'video-my-video-test-r012'
    elif mismatch == 'map':
        after['map_uid'] = '270-m2'
    elif mismatch == 'video':
        config['video']['video_id'] = 'another-video'
    elif mismatch == 'agent':
        before['roster'][0]['agent'] = 'viper'
    paths = {k: tmp_path / (k+'.json') for k in ('before', 'after', 'alignment')}
    paths['replay'] = tmp_path / ('271_team' if mismatch == 'replay' else '270_team') / 'm1_test.json'
    paths['replay'].parent.mkdir()
    for k, doc in dict(before=before, after=after, alignment=config,
                       replay=dict(replayData=dict(replay, rounds=[dict(rnd, roundNum=13)]))).items():
        paths[k].write_text(json.dumps(doc))
    out = tmp_path / 'out'
    argv = ['compare', '--round', '13', '--output', str(out)]
    for name, path in paths.items():
        argv.extend(['--'+name, str(path)])
    monkeypatch.setattr(sys, 'argv', argv)
    if mismatch:
        with pytest.raises(ValueError):
            main()
        assert not out.exists()
    else:
        main()
        receipt = json.loads((out/'receipt.json').read_bytes())
        shifts = {v['shift_ms']: v for v in json.loads((out/'time-sensitivity.json').read_bytes())}
        assert shifts[-250]['status'] == 'unavailable' and 'after' in shifts[0]
        assert set(receipt['outputs_sha256']) == {'comparison.json', 'input-freeze.json', 'time-sensitivity.json'}
