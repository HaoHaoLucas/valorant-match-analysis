"""End-to-end recovery must preserve evidence and distinguish shared estimates."""
import copy
import pytest

from src.vod_enrichment.trajectory_occlusion_recovery import recover_reconstruction
from test_trajectory_occlusion_groups import fixture, ROSTER


POLICY = dict(score_threshold=.9, margin_threshold=.2, readability_threshold=.8,
              time_bin_ms=200, min_support_bins=2, min_distinct_crop_hashes=2)


def inputs(foreground=False):
    bundle, raw, direct = fixture(members=3, foreground=foreground)
    for bound in direct.values():
        bound['strong_agent'] = next(p['agent'] for p in ROSTER if p['player_uid'] == bound['player_uid'])
    base = dict(schema_version='trajectory-reconstruction-2', run_id='test',
                mode='video_only', map_uid='map', asset_id='asset', roster=ROSTER,
                frames=[], observations=[], provenance={})
    for o in bundle['observations']:
        players, states = [], []
        for p in ROSTER:
            ds = [d for d in o['detections'] if direct.get(d['detection_id'], {}).get('player_uid') == p['player_uid']]
            ids = [d['detection_id'] for d in ds]
            pos = ds[0]['center_plot'] if ds else [50, 50]
            players.append(dict(player_uid=p['player_uid'], life_state='alive', identity_status='assigned',
                position=pos, position_source='observed' if ds else 'prior_only', observation_ids=ids,
                uncertainty=None if ds else dict(radius_percent=100, basis='prior'), provenance={}))
            states.append(dict(player_uid=p['player_uid'], life_state='alive', detection_ids=ids))
        base['frames'].append(dict(frame_id=f"f-{o['video_ms']}", round_uid='r1', video_ms=o['video_ms'],
                                  view_valid=True, players=players))
        bundle['states'].append(dict(round_uid='r1', video_ms=o['video_ms'], players=states))
    return base, bundle, raw, direct


def recover(data, **kwargs):
    return recover_reconstruction(*data, ROSTER, policy=POLICY, **kwargs)


def test_three_member_overlap_outputs_shared_region_and_audited_revisions():
    data = inputs()
    frozen = copy.deepcopy(data)
    result, audit = recover(data)
    assert data == frozen
    assert result['schema_version'] == 'trajectory-reconstruction-3'
    assert len(result['groups']) == 1
    middle = next(f for f in result['frames'] if f['video_ms'] == 1200)
    group = middle['players'][:3]
    assert all(p['position_source'] == 'group_shared' and not p['observation_ids'] for p in group)
    assert len({tuple(p['position']) for p in group}) == 1
    assert all(p['identity_status'] == 'ambiguous' for p in group)
    assert result['revisions']
    assert audit['applied_hints']['group_shared'] == 6
    assert all(len(f['players']) == 10 for f in result['frames'])


def test_visible_foreground_is_not_copied_as_hidden_observation():
    result, _ = recover(inputs(foreground=True))
    middle = next(f for f in result['frames'] if f['video_ms'] == 1200)
    assert middle['players'][0]['position_source'] == 'observed'
    assert all(p['position_source'] == 'group_shared' for p in middle['players'][1:3])
    assert len([p for p in middle['players'] if p['position_source'] == 'observed']) == 1
    assert result['groups'][0]['member_uids'] == ['p1', 'p2']
    assert 'p0' not in result['groups'][0]['candidate_member_uids']


def test_old_tracker_identity_hint_cannot_initialize_a_hidden_player():
    data = inputs()
    data[2].clear()
    result, _ = recover(data, native_samples=[dict(round_uid='r1', video_ms=1200,
        center_px=[100, 100], position=[25, 25], player_uid='p9', member_uids=['p8', 'p9'])])
    assert result['groups'] == []
    player = result['frames'][2]['players'][9]
    assert player['position_source'] == 'prior_only'


def test_old_observed_binding_without_current_raw_identity_cannot_seed_gap():
    data = inputs()
    data[2].clear()
    result, _ = recover(data)
    assert all(p['position_source'] == 'prior_only' for f in result['frames'] for p in f['players'])
    assert all(not p['provenance'].get('gap_recovery', {}).get('anchor_pts_ms')
               for f in result['frames'] for p in f['players'])


def test_verified_individual_point_survives_group_hint_for_missing_peers():
    data = inputs()
    p = data[0]['frames'][2]['players'][0]
    p.update(position=[24.8, 25], position_source='tracked',
             provenance=dict(identity_machine_evidence_ids=['d-0-0', 'd-1000-0'], evidence_ids=['native']))
    result, audit = recover(data)
    frame = result['frames'][2]
    assert frame['players'][0]['position_source'] == 'tracked'
    assert frame['players'][0]['position'] == [24.8, 25]
    assert all(peer['position_source'] == 'group_shared' for peer in frame['players'][1:3])
    assert audit['applied_hints']['verified_individual_tracking_preserved'] == 1
    timeline = result['groups'][0]['provenance']['membership_timeline']
    assert 'p0' not in next(m for m in timeline if m['video_ms'] == 1200)['member_uids']


def test_clear_direct_centers_restore_individual_positions_from_old_shared_state():
    data = inputs(foreground=True)
    p = data[0]['frames'][2]['players'][0]
    p.update(position=[50, 50], position_source='group_shared', observation_ids=[],
             group_id='stale', group_evidence_ids=['d-0-0'], identity_status='ambiguous')
    result, _ = recover(data)
    p = result['frames'][2]['players'][0]
    assert p['position_source'] == 'observed' and p['position'] == [25, 25]
    assert p['identity_status'] == 'assigned' and p['group_id'] is None
    assert not p['group_evidence_ids']


def test_rebuilding_v3_clears_old_prior_only_group_and_anchor_metadata():
    data = inputs()
    previous, _ = recover(data)
    p = previous['frames'][2]['players'][1]
    p['position_source'] = 'prior_only'
    p['provenance']['occlusion_anchor'] = dict(applied=True, status='geometry_only')
    data[2].clear()
    result, _ = recover((previous, *data[1:]))
    assert result['groups'] == []
    assert all(not p['group_id'] and not p['group_evidence_ids'] for f in result['frames'] for p in f['players'])
    assert 'occlusion_anchor' not in result['frames'][2]['players'][1]['provenance']


def test_tracked_anchor_identity_must_resolve_to_current_same_uid():
    data = inputs()
    player = data[0]['frames'][2]['players'][8]
    player.update(position=[70, 70], position_source='tracked',
        provenance=dict(anchor_verified=True, identity_machine_evidence_ids=['nonexistent'], evidence_ids=['native']))
    result, _ = recover(data)
    p = result['frames'][2]['players'][8]
    assert p['position_source'] == 'prior_only'
    assert not p['provenance']['machine_anchor_verified']


def test_native_invalid_barrier_prevents_overlap_bridge():
    data = inputs()
    data[0]['frames'][2]['view_valid'] = False
    result, _ = recover(data)
    assert not [p for p in result['frames'][2]['players'] if p['position_source'] in ('observed', 'group_shared')]
    assert not result['groups']


def test_display_compaction_keeps_native_regions_and_all_membership_alternatives():
    from src.vod_enrichment.trajectory_occlusion_recovery import display_occlusion_reconstruction
    from src.vod_enrichment.trajectory_reconstruction_schema import validate_complete_reconstruction

    result, _ = recover(inputs())
    original = copy.deepcopy(result)
    display = display_occlusion_reconstruction(result)
    assert result == original
    validate_complete_reconstruction(display)
    assert display['groups'] == result['groups']
    for old, new in zip(result['frames'], display['frames']):
        for a, b in zip(old['players'], new['players']):
            assert b['position'] == a['position'] and b['uncertainty'] == a['uncertainty']
            assert b['identity_candidates'] == a['identity_candidates']
            assert b['group_evidence_ids'] == a['group_evidence_ids'][:1]
            if a['group_evidence_ids']:
                assert b['provenance']['group_evidence_count'] == len(a['group_evidence_ids'])
    assert display['provenance']['group_membership_alternatives_preserved']
    for old, new in zip(result['revisions'], display['revisions']):
        assert new['evidence_ids'] == old['evidence_ids'][:1]
        assert new['before_source'] == old['before_source']
        assert new['after_source'] == old['after_source']
        assert new['provenance']['evidence_count'] == len(old['evidence_ids'])


def test_default_policy_is_normalized_without_explicit_config():
    result, _ = recover_reconstruction(*inputs(), ROSTER)
    assert result['schema_version'] == 'trajectory-reconstruction-3'


def test_last_known_rebuilt_from_current_evidence_and_cleared_on_revival():
    data = inputs()
    agents = {p['player_uid']: p['agent'] for p in ROSTER}
    for binding in data[3].values():
        binding['strong_agent'] = agents[binding['player_uid']]
    # A legacy unknown player's history is an identity guess with no matching
    # current raw classification. It must disappear, even if labeled observed.
    for frame in data[0]['frames']:
        frame['players'][9]['last_known'] = dict(video_ms=0, position=[91, 91],
                                                position_source='observed')
        p = frame['players'][0]
        if frame['video_ms'] == 1200:
            p.update(life_state='dead', position=None, position_source=None, observation_ids=[])
        elif frame['video_ms'] >= 1400:
            p['life_segment_id'] = 'revived'
    result, _ = recover(data)
    by_time = {f['video_ms']: f for f in result['frames']}
    assert by_time[1200]['players'][0]['last_known']['video_ms'] == 1000
    assert by_time[1400]['players'][0]['last_known'] is None
    assert all(f['players'][9]['last_known'] is None for f in result['frames'])
    assert result['provenance']['last_known_rebuilt_from_current_evidence']


def test_partial_split_and_remerge_publish_current_membership_timeline(monkeypatch):
    import src.vod_enrichment.trajectory_occlusion_recovery as module
    data = inputs()
    groups = module.build_occlusion_groups(data[1], data[2], data[3], ROSTER, policy=POLICY)
    episode = groups['episodes'][0]
    sample = copy.deepcopy(episode['frames'][-1])
    sample['video_ms'] = 1600
    episode['frames'].append(sample)
    episode['frames'][1]['member_uids'] = ['p0', 'p1']
    hints = []
    for frame in episode['frames']:
        for uid in frame['member_uids']:
            hint = copy.deepcopy(groups['frame_hints'][0])
            hint.update(video_ms=frame['video_ms'], player_uid=uid,
                        position=frame['position'], group_evidence_ids=frame['evidence_ids'])
            hints.append(hint)
    groups['frame_hints'] = hints
    monkeypatch.setattr(module, 'build_occlusion_groups', lambda *args, **kwargs: groups)
    result, _ = recover(data)
    timeline = result['groups'][0]['provenance']['membership_timeline']
    # At 1600 all three have fresh individual observations: the old hypothesis
    # must not re-add them as overlap members merely because its episode spans it.
    assert [m['member_uids'] for m in timeline] == [['p0', 'p1', 'p2'], ['p0', 'p1']]
    assert result['groups'][0]['end_video_ms'] == 1400
    middle = next(f for f in result['frames'] if f['video_ms'] == 1400)
    assert middle['players'][0]['identity_candidates'] == ['p0', 'p1']
    assert middle['players'][2]['group_id'] is None


def _tracked_scope_case(monkeypatch, evidence_ids=('d-0-0', 'd-1000-0'), time=1400):
    import src.vod_enrichment.trajectory_occlusion_recovery as module
    monkeypatch.setattr(module, 'build_occlusion_groups', lambda *args, **kwargs: dict(
        episodes=[], frame_hints=[], tracking_candidates=[]))
    data = inputs()
    frame = next(f for f in data[0]['frames'] if f['video_ms'] == time)
    frame['players'][0].update(position=[80, 80], position_source='tracked', observation_ids=[],
        provenance=dict(anchor_verified=True, identity_machine_evidence_ids=list(evidence_ids),
                        evidence_ids=['anonymous-native-position']))
    return data


def test_same_native_life_view_epoch_current_identity_can_support_tracking(monkeypatch):
    result, _ = recover(_tracked_scope_case(monkeypatch))
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert player['position_source'] == 'tracked'
    assert player['provenance']['machine_anchor_verified']


@pytest.mark.parametrize('event_source', ['baseline', 'source', 'both'])
def test_predeath_identity_cannot_support_a_postrevival_tracked_anchor(monkeypatch, event_source):
    data = _tracked_scope_case(monkeypatch)
    for name, rows in [('baseline', data[0]['frames']), ('source', data[1]['states'])]:
        if event_source not in (name, 'both'):
            continue
        for frame in rows:
            player = frame['players'][0]
            if frame['video_ms'] == 1200:
                player.update(life_state='dead', position=None, position_source=None, observation_ids=[])
            elif frame['video_ms'] >= 1400:
                player['life_segment_id'] = 'revived'
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert player['position_source'] != 'tracked'
    assert not player['provenance']['machine_anchor_verified']
    assert player['last_known'] is None


@pytest.mark.parametrize('flags', [dict(cut=True), dict(layout_valid=False), dict(registration_valid=False)])
def test_identity_support_cannot_cross_a_native_cut_or_invalid_epoch(monkeypatch, flags):
    data = _tracked_scope_case(monkeypatch)
    next(f for f in data[0]['frames'] if f['video_ms'] == 1200)['validity'] = flags
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']
    assert player['position_source'] != 'tracked'


def test_identity_support_cannot_cross_a_source_only_death_between_native_frames(monkeypatch):
    data = _tracked_scope_case(monkeypatch)
    data[1]['states'].append(dict(round_uid='r1', video_ms=1300,
        players=[dict(player_uid='p0', life_state='dead')]))
    data[1]['observations'].append(dict(round_uid='r1', video_ms=1300, view_valid=True, detections=[]))
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']


def test_invalid_declared_span_and_changed_life_segment_reject_old_support(monkeypatch):
    data = _tracked_scope_case(monkeypatch)
    data[1]['rounds'] = dict(r1=dict(invalid_views=[dict(start_ms=1100, end_ms=1300)]))
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']
    data = _tracked_scope_case(monkeypatch)
    for frame in data[0]['frames']:
        if frame['video_ms'] >= 1400:
            frame['players'][0]['life_segment_id'] = 'new-life'
    # Establish the old nonempty segment so a real life-ID change is explicit.
    for frame in data[0]['frames']:
        if frame['video_ms'] < 1400:
            frame['players'][0]['life_segment_id'] = 'old-life'
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']


def test_all_support_ids_must_match_current_scope_and_raw_exact_time(monkeypatch):
    data = _tracked_scope_case(monkeypatch, evidence_ids=('d-1000-0', 'd-1600-0'), time=2600)
    next(f for f in data[0]['frames'] if f['video_ms'] == 1200)['validity'] = dict(cut=True)
    result, _ = recover(data)
    assert not result['frames'][-1]['players'][0]['provenance']['machine_anchor_verified']
    data = _tracked_scope_case(monkeypatch)
    data[2]['d-1000-0']['video_ms'] = 999
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']


def test_identity_support_from_another_round_is_rejected(monkeypatch):
    data = _tracked_scope_case(monkeypatch)
    for observation in data[1]['observations']:
        if observation['video_ms'] <= 1000:
            observation['round_uid'] = 'old-round'
    for state in data[1]['states']:
        if state['video_ms'] <= 1000:
            state['round_uid'] = 'old-round'
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert not player['provenance']['machine_anchor_verified']


@pytest.mark.parametrize('old_segment,new_segment', [(None, 'new-life'), ('old-life', None)])
def test_missing_or_initial_life_id_is_not_death_boundary(monkeypatch, old_segment, new_segment):
    data = _tracked_scope_case(monkeypatch)
    for frame in data[0]['frames']:
        frame['players'][0]['life_segment_id'] = old_segment if frame['video_ms'] < 1400 else new_segment
    result, _ = recover(data)
    player = next(f for f in result['frames'] if f['video_ms'] == 1400)['players'][0]
    assert player['provenance']['machine_anchor_verified']


def test_sparse_missing_segment_events_do_not_clear_known_life_or_add_epochs():
    from src.vod_enrichment.trajectory_occlusion_recovery import _identity_scope_lookup
    def row(t,segment,life='unknown'):
        return dict(round_uid='r',video_ms=t,players=[dict(player_uid='p',life_segment_id=segment,life_state=life)])
    frames=[row(0,None),row(100,'first'),row(200,None),row(300,'first')]
    missing=row(50,None);missing['players'][0].pop('life_segment_id')
    source=dict(states=[missing,row(150,None)],observations=[row(250,None)])
    scope=_identity_scope_lookup(frames,source)
    assert len({scope('r','p',t) for t in (0,50,100,150,200,250,300)})==1
    frames.append(row(400,'second'))
    scope=_identity_scope_lookup(frames,source)
    assert scope('r','p',300)!=scope('r','p',400)


def test_real_death_and_revival_with_missing_ids_still_break_scope():
    from src.vod_enrichment.trajectory_occlusion_recovery import _identity_scope_lookup
    frames=[dict(round_uid='r',video_ms=t,players=[dict(player_uid='p',life_state=life,life_segment_id=None)])
        for t,life in ((0,'unknown'),(100,'dead'),(200,'unknown'),(300,'alive'))]
    scope=_identity_scope_lookup(frames,{})
    assert scope('r','p',100) is None
    assert scope('r','p',200) is None
    assert scope('r','p',0)!=scope('r','p',300)
    assert scope('r','p',300) is not None
