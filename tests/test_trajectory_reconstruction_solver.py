import copy
import sys

import pytest

from src.vod_enrichment.trajectory_reconstruction_schema import validate_complete_reconstruction
from src.vod_enrichment.trajectory_reconstruction_solver import reconstruct_bundle, solve_association


def bundle():
    result = {'mode': 'video_only', 'map_uid': 'm', 'asset_id': 'a',
              'roster': [{'player_uid': f'p{i}'} for i in range(10)],
              'rounds': {'r': {'video_start_ms': 0, 'video_end_ms': 3000}},
              'states': [], 'observations': []}
    for t, x in [(0, 10), (1000, 30), (2000, 50)]:
        players = [{'player_uid': f'p{i}', 'life_state': 'unknown',
                    'identity_status': 'unassigned', 'position': None, 'detection_ids': []}
                   for i in range(10)]
        players[0].update(identity_status='assigned', detection_ids=[f'd{t}'], life_segment_id='s')
        result['states'].append({'round_uid': 'r', 'video_ms': t, 'view_valid': True, 'players': players})
        result['observations'].append({'round_uid': 'r', 'video_ms': t, 'view_valid': True,
                                       'detections': [{'detection_id': f'd{t}', 'center_plot': [x, 20]}]})
    return result


def test_native_grid_complete_conditional_and_input_immutable():
    source = bundle()
    before = copy.deepcopy(source)
    result = reconstruct_bundle(source, timeline_pts_ms=[0, 33.3667, 500, 1000, 2033.3667])
    validate_complete_reconstruction(result)
    assert source == before
    assert [f['video_ms'] for f in result['frames']] == [0, 33.3667, 500, 1000, 2033.3667]
    assert all(len(f['players']) == 10 for f in result['frames'])
    middle = result['frames'][2]['players']
    assert middle[0]['position'] == [20, 20]
    assert middle[0]['position_source'] == 'interpolated'
    assert all(p['conditional_alive'] for p in middle)
    assert middle[1]['position_source'] == 'prior_only'


@pytest.mark.parametrize('binding', [{'player_uid': 'p0'}, {'candidate_uids': ['p0', 'p1']}])
def test_failed_tracking_quality_gate_preserves_conflict_and_falls_back(binding):
    source = bundle()
    c = {**binding, 'round_uid': 'r', 'video_ms': 500, 'position': [99, 99],
         'track_id': 'drifting', 'candidate_id': 'failed', 'usable_for_position': False,
         'rejection_reason': 'many_to_one_or_endpoint_drift', 'provenance': {'threshold_px': 20}}
    before = copy.deepcopy(c)
    out = reconstruct_bundle(source, timeline_pts_ms=[500], tracking_candidates=[c])
    validate_complete_reconstruction(out)
    p = out['frames'][0]['players'][0]
    assert p['position_source'] == 'interpolated' and p['position'] == [20, 20]
    assert p['provenance']['tracking_rejections'][0]['reason'] == 'many_to_one_or_endpoint_drift'
    assert out['provenance']['rejected_tracking_candidates'] == 1
    assert out['provenance']['association']['backend'] == 'none'
    assert c == before


@pytest.mark.parametrize('invalid_in', ['states', 'observations'])
def test_invalid_view_cannot_be_observed_or_interpolation_anchor(invalid_in):
    source = bundle()
    source[invalid_in][1]['view_valid'] = False
    result = reconstruct_bundle(source, timeline_pts_ms=[500, 1000, 1500])
    assert all(f['players'][0]['position_source'] != 'observed' for f in result['frames'])
    assert all(f['players'][0]['position_source'] == 'prior_only' for f in result['frames'])
    assert result['frames'][1]['view_valid'] is False
    validate_complete_reconstruction(result)


def test_death_has_historical_anchor_even_when_output_grid_omits_it():
    source = bundle()
    source['states'][1]['players'][0]['life_state'] = 'dead'
    source['states'][2]['players'][0]['life_state'] = 'dead'
    p = reconstruct_bundle(source, timeline_pts_ms=[1500])['frames'][0]['players'][0]
    assert p['position'] is None and p['position_source'] is None
    assert not p['conditional_alive']
    assert p['last_known']['video_ms'] == 0
    assert p['last_known']['position'] == [10, 20]


def test_shared_pixels_keep_both_identities_as_ambiguous_set():
    source = bundle()
    source['states'][0]['players'][1].update(identity_status='assigned', detection_ids=['d0'])
    result = reconstruct_bundle(source, timeline_pts_ms=[0])
    a, b = result['frames'][0]['players'][:2]
    assert a['position'] == b['position'] == [10, 20]
    assert a['group_id'] == b['group_id']
    assert a['position_source'] == b['position_source'] == 'group_shared'
    assert a['identity_candidates'] == b['identity_candidates'] == ['p0', 'p1']
    validate_complete_reconstruction(result)


def test_explicit_group_track_and_provenance_are_preserved():
    candidate = {'round_uid': 'r', 'video_ms': 500, 'position': [5, 6],
                 'group_id': 'g', 'member_uids': ['p1', 'p2'], 'evidence_id': 'e',
                 'provenance': {'checkpoint_sha256': 'hash'}, 'method': 'tapnextpp'}
    result = reconstruct_bundle(bundle(), timeline_pts_ms=[500], tracking_candidates=[candidate])
    a, b = result['frames'][0]['players'][1:3]
    assert a['position'] == b['position'] == [5, 6]
    assert a['provenance']['checkpoint_sha256'] == 'hash'
    assert a['shared_observation_id'] == b['shared_observation_id'] == 'e'


def test_human_initialization_is_future_same_round_prior_with_provenance():
    source = bundle()
    anchor = {'player_uid': 'p1', 'round_uid': 'r', 'video_ms': 100,
              'position': [7, 8], 'source': 'human_initialization', 'evidence_id': 'init'}
    result = reconstruct_bundle(source, timeline_pts_ms=[0, 100, 500], config={'initialization_anchors': [anchor]})
    assert result['frames'][0]['players'][1]['position'] == [50, 50]
    for f in result['frames'][1:]:
        assert f['players'][1]['position'] == [7, 8]
        assert f['players'][1]['position_source'] == 'prior_only'
        assert f['players'][1]['provenance']['anchor'] == anchor


def test_fabricated_detection_anchor_rejected():
    candidate = {'round_uid': 'r', 'video_ms': 500, 'position': [5, 6], 'player_uid': 'p1',
                 'anchor': {'video_ms': 0, 'detection_id': 'd0'}}
    with pytest.raises(ValueError, match='anchor'):
        reconstruct_bundle(bundle(), tracking_candidates=[candidate])


def test_real_detection_anchor_is_checked_and_kept_as_tracking():
    candidate = {'round_uid': 'r', 'video_ms': 500, 'position': [5, 6], 'player_uid': 'p0',
                 'anchor': {'video_ms': 0, 'detection_id': 'd0'}}
    p = reconstruct_bundle(bundle(), timeline_pts_ms=[500], tracking_candidates=[candidate])['frames'][0]['players'][0]
    assert p['position_source'] == 'tracked'
    assert p['provenance']['anchor_verified'] is True
    assert p['provenance']['anchor'] == candidate['anchor']


def test_reused_track_id_in_different_rounds_does_not_intersect_uid_candidates():
    source = bundle()
    second_states = copy.deepcopy(source['states'])
    for state in second_states:
        state['round_uid'] = 'r2'
        state['video_ms'] += 3000
    source['states'].extend(second_states)
    source['rounds']['r2'] = {'video_start_ms': 3000, 'video_end_ms': 6000}
    candidates = [{'round_uid': rid, 'video_ms': t, 'position': [5, 6], 'track_id': 'same',
                   'candidate_uids': [uid]} for rid, t, uid in [('r', 500, 'p1'), ('r2', 3500, 'p2')]]
    result = reconstruct_bundle(source, timeline_pts_ms=[500, 3500], tracking_candidates=candidates,
                                config={'association_backend': 'greedy'})
    assert result['frames'][0]['players'][1]['position_source'] == 'tracked'
    assert result['frames'][1]['players'][2]['position_source'] == 'tracked'
    assert result['provenance']['association']['fragment_count'] == 2


def test_declared_rib_tracking_rejected_in_video_only():
    candidate = {'round_uid': 'r', 'video_ms': 500, 'position': [5, 6], 'player_uid': 'p1',
                 'provenance': {'source': 'rib_assisted'}}
    with pytest.raises(ValueError, match='RIB'):
        reconstruct_bundle(bundle(), tracking_candidates=[candidate])
    source = bundle()
    source['mode'] = 'rib_assisted'
    reconstruct_bundle(source, tracking_candidates=[candidate])


def test_ten_unique_roster_required():
    source = bundle()
    source['roster'].pop()
    with pytest.raises(ValueError, match='ten'):
        reconstruct_bundle(source)


def test_missing_ortools_reports_honest_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ortools.sat.python', None)
    result = solve_association([{'fragment_id': 'f', 'start_ms': 0, 'end_ms': 1,
                                 'candidate_uids': ['p0']}], backend='cp_sat')
    assert result['backend'] == 'greedy'
    assert result['reason'] == 'ortools_unavailable'
    assert result['status'] == 'fallback'
    assert result['globally_optimal'] is False


def test_real_cp_sat_preserves_shared_capacity_conflicts_and_distinct_top_k():
    pytest.importorskip('ortools.sat.python.cp_model')
    fragments = [
        {'fragment_id': 'group', 'start_ms': 0, 'end_ms': 100,
         'group_id': 'g', 'member_uids': ['p0', 'p1'], 'capacity': 2,
         'costs': {'p0': -10, 'p1': -10}, 'end_position': [10, 20]},
        {'fragment_id': 'overlap', 'start_ms': 50, 'end_ms': 100,
         'candidate_uids': ['p0'], 'costs': {'p0': 1}},
        {'fragment_id': 'next', 'start_ms': 200, 'end_ms': 300,
         'candidate_uids': ['p0', 'p1'], 'start_position': [12, 20]},
    ]
    result = solve_association(fragments, backend='cp_sat', top_k=3, time_limit_s=5)
    assert result['backend'] == 'cp_sat'
    assert result['globally_optimal'] is True
    assert result['status'] == 'OPTIMAL'
    assert len(result['solutions']) == 3
    assert result['solutions'][0]['assignments']['group'] == ['p0', 'p1']
    vectors = set()
    for solution in result['solutions']:
        assignments = solution['assignments']
        assert len(assignments['group']) <= 2
        assert len(assignments['next']) <= 1
        assert not ('p0' in assignments['group'] and 'p0' in assignments['overlap'])
        vectors.add(tuple((key, tuple(values)) for key, values in sorted(assignments.items())))
        assert solution['objective'] == solution['best_bound']
    assert len(vectors) == 3
    assert result['temporal_edges'] > 0


@pytest.mark.parametrize('grid', [[500, 1000, 1500], [500, 1500]])
def test_native_cut_cannot_supply_anchor_history_or_interpolation(grid):
    source = bundle()
    cfg = dict(schema_version='trajectory-reconstruction-2', frame_validity=[
        dict(round_uid='r', video_ms=1000, cut=True)])
    result = reconstruct_bundle(source, timeline_pts_ms=grid, config=cfg)
    for f in result['frames']:
        p = f['players'][0]
        assert p['position_source'] == 'prior_only'
        assert p['position'] != [30, 20]
        assert p['last_known']['video_ms'] == 0


def test_declared_replay_blocks_native_track_until_half_open_end():
    source = bundle()
    source['rounds']['r']['spans'] = [dict(kind='replay', video_start_ms=300, video_end_ms=600)]
    valid = [dict(round_uid='r', video_ms=t, layout_valid=True, registration_valid=True) for t in (300, 500, 600)]
    tracks = [dict(round_uid='r', video_ms=t, player_uid='p1', position=[11, 22]) for t in (300, 500, 600)]
    result = reconstruct_bundle(source, timeline_pts_ms=[300, 500, 600], tracking_candidates=tracks,
                                config=dict(schema_version='trajectory-reconstruction-2', frame_validity=valid))
    assert [(f['view_valid'], f['players'][1]['position_source']) for f in result['frames']] == [
        (False, 'prior_only'), (False, 'prior_only'), (True, 'tracked')]
