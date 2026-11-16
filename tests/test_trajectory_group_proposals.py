from src.vod_enrichment.trajectory_group_proposals import propose_groups
from src.vod_enrichment.trajectory_recovery_schedule import schedule_recovery


def fixture():
    players = [dict(player_uid=f'p{i}', life_state='unknown', detection_ids=[]) for i in range(10)]
    bundle = dict(states=[dict(round_uid='r', video_ms=100, players=players)],
        rounds={'r':dict(video_start_ms=0, video_end_ms=300)},
        observations=[dict(round_uid='r', video_ms=100, view_valid=True,
                           detections=[dict(detection_id='merged-visible', center_plot=[20, 20])])])
    rows = [dict(round_uid='r', video_ms=t, position=xy, candidate_uids=[uid], track_id=uid,
                 candidate_id=f'{uid}:{t}') for t, aa, bb in [(0,[16,20],[24,20]),(100,[20,20],[20,20]),(200,[16,20],[24,20])]
            for uid, xy in [('p0',aa),('p1',bb)]]
    return bundle, rows


def test_entry_merge_exit_keeps_group_uncertainty_and_fixed_population():
    bundle, rows = fixture()
    result = propose_groups(bundle, rows)
    assert result['population_size'] == 10 and len(result['roster']) == 10
    assert result['sufficient_groups'] == 1
    p = result['proposals'][0]
    assert p['entry_candidate_ids'] and p['exit_candidate_ids']
    assert not p['membership_confirmed']
    assert p['tracking_candidate']['member_uids'] == ['p0','p1']
    assert 'merged-visible' in p['tracking_candidate']['group_evidence_ids']


def test_drift_collision_without_exit_or_visual_merge_is_insufficient():
    bundle, rows = fixture()
    rows = [c for c in rows if c['video_ms'] < 200]
    result = propose_groups(bundle, rows)
    assert result['sufficient_groups'] == 0
    assert 'missing_separate_exit_tracks' in result['proposals'][0]['reasons']
    assert 'tracking_candidate' not in result['proposals'][0]


def test_reanchor_query_count_does_not_reduce_population():
    bundle, rows = fixture()
    result = schedule_recovery(bundle, rows)
    task = result['tasks'][0]
    assert task['query_count'] == 1 and task['population_size'] == 10
    assert len(task['unrepresented_uids']) == 10


def test_known_dead_member_blocks_shared_hypothesis():
    bundle, rows = fixture()
    bundle['states'][0]['players'][0]['life_state'] = 'dead'
    result = propose_groups(bundle, rows)
    assert result['sufficient_groups'] == 0
    assert 'candidate_members_conflict_with_known_death' in result['proposals'][0]['reasons']
