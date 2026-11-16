from src.vod_enrichment.stage1_model_compare import normalize_class, choose, predictions_for, score_frame


def roster():
    return [dict(player_uid='a',agent='omen',team_uid='A'),dict(player_uid='b',agent='viper',team_uid='B')]


def test_multiclass_mapping_keeps_agent_and_side_without_assuming_team():
    assert normalize_class('Ally_Brimstione')==('brimstone','Ally')
    assert normalize_class('Enemy_Chamber')==('chamber','Enemy')
    assert normalize_class('player_icon')==(None,None)


def test_unknown_ties_and_nonplayer_never_become_agent_claims():
    assert choose({'omen':.6,'viper':.6},.6) is None
    assert choose({'non_player':.8,'omen':.7},.4) is None
    assert choose({'omen':.59},.6) is None


def test_wrong_agent_remains_spatial_true_positive_and_identity_error():
    targets=dict(annotations=[dict(center_readable=True,center_px=[5,5],box=[0,0,10,10],player_slot=1)])
    c,_,_,_=score_frame([dict(box=[0,0,10,10],agent='viper',uid='b')],targets,roster())
    assert c['tp']==1 and c['fn']==0 and c['agent_assigned']==1 and c['agent_correct']==0
    assert c['uid_assigned']==1 and c['uid_correct']==0


def test_duplicate_player_bindings_are_revoked():
    d=dict(score=.9,box=[0,0,10,10],scores=dict(template={'omen':.8}),colour={'label':'red'})
    result=predictions_for(dict(detections=[d,d],teams={'red':['A']}),'template',roster())
    assert all(p['agent']=='omen' and p['uid'] is None for p in result)


def test_unreadable_region_masks_only_unmatched_detections():
    ref=dict(annotations=[dict(center_readable=True,center_px=[5,5],box=[0,0,10,10],player_slot=1),
                          dict(center_readable=False,box=[30,30,40,40])])
    ps=[dict(box=[0,0,10,10],agent='omen',uid='a'),dict(box=[30,30,40,40],agent='omen',uid='a')]
    c,_,_,_=score_frame(ps,ref,roster())
    assert c['tp']==1 and c['fp']==0 and c['masked']==1 and c['agent_assigned_fp']==0


def test_sova_guard_fills_missing_class_without_changing_roster_binding_rules():
    from src.vod_enrichment.stage1_model_compare_extras import hybrid
    frame=dict(teams={'red':['A']},detections=[dict(scores={'template':{'omen':.3}},
               sova_guard={'accepted':True},colour={'label':'red'})])
    result=hybrid(frame,[dict(player_uid='s',agent='sova',team_uid='A')])
    assert result[0]['agent']=='sova' and result[0]['uid']=='s'


def test_conflicting_accepted_template_and_sova_guard_abstain():
    from src.vod_enrichment.stage1_model_compare_extras import hybrid
    frame=dict(teams={'red':['A']},detections=[dict(scores={'template':{'omen':.8}},
               sova_guard={'accepted':True},colour={'label':'red'})])
    result=hybrid(frame,roster())
    assert result[0]['agent'] is None and result[0]['uid'] is None
