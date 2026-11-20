import copy

import pytest

from src.vod_enrichment.trajectory_gap_recovery import (
    derive_motion_parameters, recover_trajectory_gaps,
)


def frame(t, point=None, source='observed', **changes):
    player = dict(player_uid='p', life_state='alive', life_segment_id='life-1',
                  identity_status='assigned', position=point,
                  position_source=source if point is not None else None,
                  observation_ids=['e'+str(t)] if point is not None else [],
                  conditional_alive=False, provenance={})
    player.update(changes.pop('player', {}))
    return dict(round_uid='r', video_ms=t, players=[player], view_valid=True,
                **changes)


def players(rows, **kwargs):
    return [f['players'][0] for f in recover_trajectory_gaps(rows, **kwargs)['frames']]


@pytest.mark.parametrize('gap', [200, 500, 1000, 2000])
def test_short_native_pts_gap_and_observation_immutability(gap):
    rows = [frame(0, [20., 40.]), frame(gap/2), frame(gap, [20.+gap/1000, 40.])]
    before = copy.deepcopy(rows)
    out = recover_trajectory_gaps(rows)
    assert rows == before
    assert out['frames'][0] == rows[0]
    assert out['frames'][2] == rows[2]
    missing = out['frames'][1]['players'][0]
    assert missing['position_source'] == 'interpolated'
    assert missing['position'] == pytest.approx([20.+gap/2000, 40.])
    assert [f['video_ms'] for f in out['frames']] == [0, gap/2, gap]
    assert missing['uncertainty']['confidence'] is None


def test_exact_fractional_native_pts_retained():
    rows = [frame(0, [20, 40]), frame(16.683), frame(200, [21, 40])]
    out = recover_trajectory_gaps(rows)
    assert out['frames'][1]['video_ms'] == 16.683


def test_one_sided_half_second_and_expanding_long_prior():
    out = players([frame(0, [10, 10]), frame(100, [11, 10]),
                   frame(600), frame(601), frame(2100), frame(8100)])
    assert out[2]['position_source'] == 'extrapolated'
    assert out[2]['position'][0] > 11
    assert all(p['position_source'] == 'prior_only' for p in out[3:])
    radii = [p['uncertainty']['radius_percent'] for p in out[3:]]
    assert radii == sorted(radii)


def test_backward_one_sided_and_no_anchor_prior():
    out = players([frame(0), frame(300, [10, 10]), frame(400, [11, 10])])
    assert out[0]['position_source'] == 'extrapolated'
    assert out[0]['position'][0] < 10
    out = players([frame(0), frame(1000)])
    assert all(p['position_source'] == 'prior_only' and p['position'] == [50, 50] for p in out)
    assert out[0]['uncertainty']['radius_percent'] == 100


def test_explicit_unresolved_mode_has_no_invented_coordinate_or_conditional_alive():
    out = players([frame(0, player={'life_state': 'unknown'})], unsupported_policy='unresolved')
    assert out[0]['position'] is None and out[0]['position_source'] is None
    assert out[0]['conditional_alive'] is False
    assert out[0]['uncertainty']['radius_percent'] == 100
    assert out[0]['provenance']['method'] == 'unresolved_no_anchor'
    assert out[0]['provenance']['gap_recovery']['reason'] == 'unresolved_no_anchor'


def test_gap_helper_shares_initialization_missing_id_and_real_life_boundary_policy():
    rows=[frame(0,[10,10],player={'life_segment_id':None}),frame(100),frame(200,[12,10])]
    assert players(rows)[1]['position_source']=='interpolated'
    rows[1]['players'][0]['life_segment_id']=None
    assert players(rows)[1]['position_source']=='interpolated'
    rows[2]['players'][0]['life_segment_id']='new-life'
    rows[0]['players'][0]['life_segment_id']='old-life'
    out=players(rows)
    assert out[1]['provenance']['gap_recovery']['anchor_pts_ms']==[0]


def test_unknown_after_dead_is_not_positive_revival_evidence():
    out=players([frame(0,[10,10]),frame(100,player={'life_state':'dead'}),
        frame(200,player={'life_state':'unknown'}),frame(300,[20,20],player={'life_state':'alive'})],
        unsupported_policy='unresolved')
    assert out[2]['position'] is None and not out[2]['conditional_alive']
    assert out[2]['provenance']['gap_recovery']['anchor_pts_ms']==[]


def test_long_two_sided_gap_is_prior_even_near_endpoint():
    out = players([frame(0, [10, 10]), frame(100), frame(4900), frame(5000, [20, 10])])
    assert all(p['position_source'] == 'prior_only' for p in out[1:3])
    assert out[1]['position'][0] < out[2]['position'][0]


@pytest.mark.parametrize('validity', [{'cut': True}, {'registration_valid': False}, {'layout_valid': False}])
def test_invalid_native_barriers_cannot_bridge(validity):
    out = players([frame(0, [10, 10]), frame(500, validity=validity), frame(600), frame(1000, [12, 10])])
    assert out[1]['position_source'] == 'prior_only'
    assert out[1]['provenance']['gap_recovery']['anchor_pts_ms'] == []
    assert out[2]['position_source'] == 'extrapolated'
    assert out[2]['provenance']['gap_recovery']['anchor_pts_ms'] == [1000]


def test_dead_revival_round_and_life_segment_barriers():
    rows = [frame(0, [10, 10]), frame(100, player={'life_state': 'dead'}),
            frame(200, player={'life_segment_id': 'life-2'}),
            frame(300, [30, 30], player={'life_segment_id': 'life-2'}),
            frame(400, player={'life_segment_id': 'life-3'})]
    out = players(rows)
    assert out[1]['position'] is None and out[1]['position_source'] is None
    assert out[2]['provenance']['gap_recovery']['anchor_pts_ms'] == [300]
    assert out[4]['position_source'] == 'prior_only'
    rows = [frame(0, [10, 10]), {**frame(200), 'round_uid': 'next'}]
    assert players(rows)[1]['position_source'] == 'prior_only'


def test_unknown_life_conditional_and_old_estimates_never_anchors():
    rows = [frame(0, [1, 1], source='interpolated'),
            frame(100, [2, 2], source='prior_only'),
            frame(200, player={'life_state': 'unknown'})]
    out = players(rows)
    assert all(p['position_source'] == 'prior_only' for p in out)
    assert out[-1]['conditional_alive']
    assert out[-1]['provenance']['gap_recovery']['anchor_pts_ms'] == []


def test_impossible_speed_uses_two_hypotheses_without_midpoint():
    out = players([frame(0, [10, 10]), frame(100), frame(200, [90, 90])])
    middle = out[1]
    assert middle['position_source'] == 'prior_only'
    assert middle['position'] in ([10, 10], [90, 90])
    assert len(middle['uncertainty']['regions']) == 2
    assert middle['provenance']['gap_recovery']['reason'] == 'anchor_speed_gate'


def test_symmetric_direction_conflict_is_not_averaged():
    rows = [frame(0, [10, 10]), frame(100, [11, 10]), frame(600),
            frame(1100, [11, 10]), frame(1200, [12, 10])]
    middle = players(rows)[2]
    assert middle['position_source'] == 'prior_only'
    assert middle['provenance']['gap_recovery']['reason'] == 'forward_backward_disagreement'
    assert len(middle['uncertainty']['regions']) == 2
    assert middle['position'] in ([16., 10.], [6., 10.])
    assert middle['position'] != [11., 10.]


def test_tracked_anchor_requires_evidence_and_is_preserved():
    tracked = frame(0, [10, 10], source='tracked', player={
        'provenance': {'anchor_verified': True, 'evidence_ids': ['tracker-a']}})
    out = recover_trajectory_gaps([tracked, frame(100)])
    assert out['frames'][0] == tracked
    assert out['frames'][1]['players'][0]['position_source'] == 'extrapolated'
    ungrounded = frame(0, [10, 10], source='tracked', player={'observation_ids': []})
    assert players([ungrounded, frame(100)])[1]['position_source'] == 'prior_only'


def test_fit_deterministic_frozen_disjoint_tracks_and_fallback():
    track = {'track_id': 'a', 'player_uid': 'p', 'frozen': True, 'evidence_id': 'clear-a',
             'samples': [{'round_uid': 'training', 'video_ms': i*100, 'position': [10+i*.1, 20]}
                         for i in range(25)]}
    first = derive_motion_parameters([track])
    assert first == derive_motion_parameters([track])
    assert first['basis'] == 'frozen_nonoverlapping_clear_tracks'
    assert first['tuning_labels_used'] is False
    overlap = derive_motion_parameters([track], target_spans={'training': [(0, 3000)]})
    assert overlap['rejected_tracks'] == {'overlapping_interval': 1}
    assert 'fallback' in overlap['basis']
    assert 'fallback' in derive_motion_parameters([])['basis']


def test_rejects_duplicate_pts_nan_and_broadened_horizons():
    with pytest.raises(ValueError):
        recover_trajectory_gaps([frame(0), frame(0)])
    with pytest.raises(ValueError):
        recover_trajectory_gaps([frame(float('nan'))])
    with pytest.raises(ValueError):
        recover_trajectory_gaps([], config={'max_extrapolation_ms': 501})


@pytest.mark.parametrize('provenance', [
    {'anchor': {'verified': False}, 'evidence_ids': ['unchecked']},
    {'anchor': {'verified': True}, 'evidence_ids': ['unchecked']},
    {'anchor_verified': 1, 'evidence_ids': ['unchecked']},
    {'machine_anchor_verified': True, 'evidence_ids': ['tracker']},
    {'machine_anchor_verified': True, 'identity_machine_evidence_ids': []},
    {'machine_anchor_verified': 1, 'identity_machine_evidence_ids': ['identity-a']},
])
def test_unverified_anchor_metadata_cannot_seed_gap_estimates(provenance):
    rows = [frame(0, [10, 10], source='tracked', player={'provenance': provenance}), frame(100)]
    out = players(rows)
    assert out[1]['position_source'] == 'prior_only'
    assert out[1]['provenance']['gap_recovery']['anchor_pts_ms'] == []


def test_verified_machine_identity_evidence_can_anchor_without_becoming_gold():
    provenance = {'machine_anchor_verified': True, 'identity_machine_evidence_ids': ['identity-a'],
                  'human_confirmed': False}
    tracked = frame(0, [10, 10], source='tracked', player={'provenance': provenance, 'observation_ids': []})
    rows = [tracked, frame(100)]
    out = recover_trajectory_gaps(rows)
    assert out['frames'][0] == tracked
    assert out['frames'][1]['players'][0]['position_source'] == 'extrapolated'
    assert not out['frames'][0]['players'][0]['provenance']['human_confirmed']
