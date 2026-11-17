from src.vod_enrichment.trajectory_compact_video import (
    reject_duplicate_uids, states_with_identity, temporal_at_diagnostic, apply_team_color,
)


def observation(t=100, valid=True):
    return dict(video_ms=t, round_uid='r1', view_valid=valid,
                detections=[dict(detection_id='a',center_px=[5,5],center_plot=[10,10])])


def test_duplicate_and_invalid_uid_claims_are_not_published():
    obs=observation();obs['detections'].append(dict(detection_id='b'))
    bound={'a':dict(player_uid='p1'),'b':dict(player_uid='p1')}
    out=reject_duplicate_uids([obs],bound)
    assert out['a']['player_uid'] is None and out['b']['player_uid'] is None
    assert bound['a']['player_uid']=='p1'
    assert reject_duplicate_uids([observation(valid=False)],bound)['a']['player_uid'] is None


def test_identity_update_preserves_life_and_does_not_locate_dead():
    players=[dict(player_uid='p1',life_state='dead'),dict(player_uid='p2',life_state='unknown')]
    bundle=dict(observations=[observation()],states=[dict(video_ms=100,players=players)])
    dead=states_with_identity(bundle,{'a':dict(player_uid='p1')})
    assert dead['states'][0]['players'][0]['position'] is None
    assert dead['states'][0]['players'][0]['identity_status']=='unassigned'
    assert dead['states'][0]['players'][0]['obs_status'] is None
    unknown=states_with_identity(bundle,{'a':dict(player_uid='p2')})
    p=unknown['states'][0]['players'][1]
    assert p['life_state']=='unknown' and p['position'] is None and p['detection_ids']==['a']
    assert 'position' not in players[1]


def tracks():
    return [dict(tracklet_id='t1',round_uid='r1',samples=[
        dict(video_ms=0,center_px=[4,5]),dict(video_ms=200,center_px=[6,5])])]


def test_diagnostic_transfer_requires_unambiguous_bracketing_geometry():
    bindings=[dict(tracklet_id='t1',player_uid='p1',evidence_ids=['clear_later'])]
    direct={'a':dict(player_uid=None,strong_agent=None)}
    out=temporal_at_diagnostic(observation(),tracks(),bindings,direct)
    assert out['a']['player_uid']=='p1' and out['a']['evidence_ids']==['clear_later']
    assert out['a']['candidate_uid']=='p1' and out['a']['identity_status']=='candidate'
    assert temporal_at_diagnostic(observation(500),tracks(),bindings,direct)['a']['player_uid'] is None
    assert temporal_at_diagnostic(observation(valid=False),tracks(),bindings,direct)['a']['player_uid'] is None
    assert temporal_at_diagnostic(observation(),tracks()*2,bindings,direct)['a']['player_uid'] is None


def test_diagnostic_transfer_does_not_override_strong_identity_or_negative():
    bindings=[dict(tracklet_id='t1',player_uid='p1',evidence_ids=['clear_later'])]
    conflict={'a':dict(player_uid='p2',strong_agent='viper')}
    out=temporal_at_diagnostic(observation(),tracks(),bindings,conflict)
    assert out['a']['player_uid'] is None and out['a']['reason']=='diagnostic_path_identity_conflict'
    negative={'a':dict(player_uid=None,strong_agent='non_player')}
    assert temporal_at_diagnostic(observation(),tracks(),bindings,negative)['a']['player_uid'] is None


def test_color_requires_named_mapping_and_can_follow_side_swap():
    def mapping(team):
        return dict(team_uid=team,evidence=[dict(identity_verified=True,slot_index=0)])
    pred=dict(identity_probabilities={'sova':.99},team_uid='stale',
              team_binding_independent=True,team_binding_evidence_ids=['stale'])
    apply_team_color(pred,dict(label='red'),observation(),{})
    assert 'team_uid' not in pred
    apply_team_color(pred,dict(label='red'),observation(),{'red':mapping('A'),'teal':mapping('B')})
    assert pred['team_uid']=='A'
    apply_team_color(pred,dict(label='red'),observation(200),{'red':mapping('B'),'teal':mapping('A')})
    assert pred['team_uid']=='B' and ':200:' in pred['team_binding_evidence_ids'][0]
    assert pred['identity_probabilities']=={'sova':.99}
    apply_team_color(pred,dict(label=None),observation(),{'red':mapping('A')})
    assert 'team_uid' not in pred and 'team_binding_evidence_ids' not in pred


def test_conflicting_or_unverified_hud_never_creates_team_binding():
    good=dict(team_uid='A',evidence=[dict(identity_verified=True,slot_index=0)])
    for teams in ({'red':good,'teal':good},
                  {'red':dict(team_uid='A',evidence=[dict(identity_verified=False)])},
                  {'red':dict(team_uid='A',evidence=[])}):
        assert 'team_uid' not in apply_team_color({},dict(label='red'),observation(),teams)


def test_cached_team_evidence_keeps_original_pts_and_global_preserves_direct():
    team=dict(team_uid='A',start_ms=25,evidence=[dict(identity_verified=True,slot_index=1)])
    out=apply_team_color({},dict(label='red'),observation(200),{'red':team})
    assert out['team_binding_evidence_ids']==['hud:r1:25:1']
    direct={'a':dict(player_uid='p2',strong_agent='viper')}
    bindings=[dict(tracklet_id='t1',player_uid='p1',evidence_ids=['clear_later'])]
    assert temporal_at_diagnostic(observation(),tracks(),bindings,direct,preserve_direct=True)==direct
