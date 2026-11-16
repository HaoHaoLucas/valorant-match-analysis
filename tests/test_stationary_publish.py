import copy

import pytest

from src.vod_enrichment import stationary_publish as publish
from src.vod_enrichment import store


def inputs():
    alignment = [{'kind': 'live', 'video_start_ms': 0, 'video_end_ms': 10000,
                  'action_start_ms': 0, 'action_end_ms': 10000, 'error_ms': 1500}]
    evidence = {'asset_id': 'source', 'video_ms': 3000, 'frame_ms': 1000/60}
    quality = {'status': 'candidate', 'method': 'inferred', 'score': .5,
               'time_error_ms': 1517, 'spatial_error_percent': None}
    frame = {'action_ms': 3000, 'valid_until_ms': 3100,
             'geometry': {'kind': 'circle', 'center': [50, 50], 'radius': 3},
             'evidence': evidence, 'quality': quality}
    item = {'id': 'smoke-1', 'category': 'smoke', 'geometry_frames': [frame],
            'active_intervals': [], 'evidence': [evidence], 'quality': quality}
    auto = {'map_id': '270-m1', 'round_num': 1, 'generation': 'original',
            'source': {}, 'coverage': {}, 'alignment': alignment, 'utility_instances': [item]}
    visual = {'map_id': '270-m1', 'round_num': 1, 'version': 'utility-pipeline-3',
              'base_digest': store.digest(auto), 'fingerprint': 'scan',
              'utility_instances': [item], 'alignment': alignment, 'id_aliases': {}}
    attr = {'version': 'old-owners', 'map_id': '270-m1', 'round_num': 1,
            'base_digest': store.digest(store._visual_overlay(auto, visual)),
            'updates': {'smoke-1': {'player_id': 'WRONG_ARCHIVE', 'ability_id': 'dark-cover',
                                    'attribution': {'status': 'inferred', 'features': {'accepted': False}}}},
            'calibration': {'status': 'calibrated', 'team_to_colour': {'A': 'teal', 'B': 'red'}}}
    record = {'id': 'smoke-1', 'status': 'supported', 'geometry_frames': [frame],
              'observed_intervals': [{'start_ms': 3000, 'end_ms': 3100}],
              'evidence': [evidence], 'alignment_version': store.digest(alignment),
              'lifecycle_events': [], 'observed_colour': 'red',
              'transition': {'status': 'supported', 'marker_action_ms': 2000},
              'samples': [{'video_ms': 3000}], 'merge_candidates': [{'id': 'possible-duplicate'}]}
    stationary = {'status': 'processed', 'fingerprint': 'native', 'records': {'smoke-1': record}}
    ctx = {'players': [{'player_id': '1', 'team': 'A', 'agent': 'omen'},
                       {'player_id': '2', 'team': 'B', 'agent': 'omen'}],
           'casts': [{'id': 'a', 'player_id': '1', 'ability_id': 'dark-cover', 'action_ms': 2000, 'category': 'smoke'},
                     {'id': 'b', 'player_id': '2', 'ability_id': 'dark-cover', 'action_ms': 2000, 'category': 'smoke'}]}
    return auto, visual, attr, stationary, ctx


def test_native_colour_recomputes_identity_and_never_creates_obstruction():
    args = inputs()
    before = copy.deepcopy(args)
    visual, attr = publish.prepare(*args)
    assert args == before
    item = visual['utility_instances'][0]
    assert item['active_intervals'] == [] and item['activation_state'] == 'unknown'
    assert item['quality']['status'] == 'candidate'
    assert attr['updates']['smoke-1']['player_id'] == '2'
    assert attr['updates']['smoke-1']['cast_id'] == 'b'
    assert visual['coverage']['stationary_recovery']['duplicate_candidates'] == 1
    assert visual['id_aliases'] == {}
    assert visual['fingerprint'] == args[1]['fingerprint']
    assert attr['stationary_fingerprint'] == visual['coverage']['stationary_recovery']['fingerprint']
    assert attr['base_digest'] == store.digest(store._visual_overlay(args[0], visual))


def test_lost_team_calibration_and_unknown_recovery_cannot_copy_prior_owner():
    args = list(inputs())
    args[2]['calibration'] = {'status': 'unknown', 'team_to_colour': {}}
    _, attr = publish.prepare(*args)
    assert attr['updates']['smoke-1']['player_id'] is None
    assert attr['updates']['smoke-1']['attribution']['status'] == 'ambiguous'
    args[3]['records']['smoke-1']['status'] = 'unknown'
    assert publish.prepare(*args) is None


def test_same_player_multiple_casts_keep_identity_but_not_exact_cast():
    args = list(inputs())
    args[4]['casts'].append({**args[4]['casts'][1], 'id': 'b2', 'action_ms': 2100})
    _, attr = publish.prepare(*args)
    patch = attr['updates']['smoke-1']
    assert patch['player_id'] == '2' and patch['ability_id'] == 'dark-cover'
    assert patch['cast_id'] is None


def test_pending_clock_review_requires_remapping_first():
    args = list(inputs())
    args[3]['records']['smoke-1']['alignment_version'] = 'reviewed-new-clock'
    with pytest.raises(store.ConflictError, match='Reprocess'):
        publish.prepare(*args)


def test_stale_upstream_or_native_evidence_is_rejected():
    args = list(inputs())
    args[2]['base_digest'] = 'other'
    with pytest.raises(store.ConflictError):
        publish.prepare(*args)
    args[3]['status'] = 'stale'
    with pytest.raises(ValueError, match='stale'):
        publish.prepare(*args)


def test_stable_id_is_preserved_without_reviving_alias_source():
    args = list(inputs())
    args[1]['utility_instances'][0]['id'] = 'replacement'
    args[1]['id_aliases']['smoke-1'] = 'replacement'
    args[2]['base_digest'] = store.digest(store._visual_overlay(args[0], args[1]))
    assert publish.prepare(*args) is None
