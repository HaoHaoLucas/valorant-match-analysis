import copy
import pytest
from src.vod_enrichment.trajectory_adaptive_schedule import Policy, sample_native, schedule_bundle, pixel_transform


SOURCE={'avatar_diameter_px':18,'registration':{'rect':[0,0,400,400],
    'homography':[[.25,0,0],[0,.25,0],[0,0,1]]}}


def bundle(n=100):
    return dict(map_uid='map',frames=[dict(round_uid='round',video_ms=i*100.,view_valid=True,
        players=[dict(player_uid='anonymous',life_state='alive',life_segment_id='one',
            position=[10.,10.],position_source='observed',identity_status='assigned')]) for i in range(n)])


def test_healthy_baseline_has_no_windows():
    assert schedule_bundle(bundle(),SOURCE)[0]==[]


def test_persistent_group_and_whole_interval_coverage():
    b=bundle()
    for f in b['frames'][30:60]:f['players'][0]['position_source']='group_shared'
    windows,_=schedule_bundle(b,SOURCE)
    assert len(windows)==1
    w=windows[0];a=w['action_ranges'][0]
    assert a['start_video_ms']==3000 and a['end_video_ms']==6000
    assert a['anchor_before_ms']==2900 and a['anchor_after_ms']==6000
    assert w['start_video_ms']==1000 and w['end_video_ms']==8000
    assert set(w['detection_native_pts'])<=set(w['native_pts'])


def test_no_anchor_expansion_stops_at_death_invalid_and_revival():
    b=bundle()
    for f in b['frames']:f['players'][0].update(position_source='prior_only',provenance={'position_evidence_count':0})
    b['frames'][20]['players'][0]['life_state']='dead'
    b['frames'][60]['validity']={'cut':True}
    for f in b['frames'][70:]:f['players'][0]['life_segment_id']='two'
    ws,_=schedule_bundle(b,SOURCE,expand_missing_anchors=True)
    actions=[a for w in ws for a in w['action_ranges']]
    assert [(a['segment_start_video_ms'],a['segment_end_video_ms']) for a in actions]==[
        (0,2000),(2100,6000),(6100,7000),(7000,10000)]
    assert all(a['context_start_video_ms']>=a['segment_start_video_ms'] and
               a['context_end_video_ms']<=a['segment_end_video_ms'] for a in actions)


def test_short_unassigned_run_does_not_trigger_but_conflict_does():
    b=bundle()
    b['frames'][20]['players'][0]['identity_status']='unassigned'
    assert not schedule_bundle(b,SOURCE)[0]
    b['frames'][20]['players'][0]['uncertainty']={'basis':'forward_backward_disagreement'}
    assert 'forward_backward_disagreement' in schedule_bundle(b,SOURCE)[0][0]['reasons']


def test_native_selection_and_no_name_timestamp_exception():
    b=bundle();b['frames'][30]['players'][0]['position']=[90,90]
    ws,_=schedule_bundle(b,SOURCE)
    assert 'unrealistic_source_jump' in ws[0]['reasons']
    changed=copy.deepcopy(b)
    for f in changed['frames']:
        f['video_ms']+=12345.6789
        f['players'][0]['player_uid']='different'
    ww,_=schedule_bundle(changed,SOURCE)
    assert [a['reasons'] for w in ww for a in w['action_ranges']]==[a['reasons'] for w in ws for a in w['action_ranges']]
    assert sample_native([0,16.68,33.37,50.05,66.73,83.41,100.1,133.47],15)==[0,66.73,133.47]


def test_unknown_life_allowed_and_no_top_k():
    b=bundle(200)
    for i,f in enumerate(b['frames']):
        f['players'][0].update(life_segment_id=None,life_state='unknown')
        if i%40==20:f['players'][0]['uncertainty']={'basis':'no_same_segment_anchor'}
    ws,_=schedule_bundle(b,SOURCE,Policy(context_ms=100,merge_gap_ms=1))
    assert len(ws)==5 and all(a['conditional_alive'] for w in ws for a in w['action_ranges'])


def test_reject_invalid_policy_and_pts():
    with pytest.raises(ValueError):Policy(detection_fps=float('nan'))
    b=bundle();b['frames'][1]['video_ms']=0
    with pytest.raises(ValueError):schedule_bundle(b,SOURCE)


def test_inverse_registration_nonuniform_projective_and_singular():
    project=pixel_transform({'homography':[[.2,.1,5],[0,.4,10],[.001,0,1]]})
    # Full-frame pixel [100,50] maps to plot [30/1.1,30/1.1].
    assert project([30/1.1,30/1.1])==pytest.approx([100,50])
    b=bundle();b['frames'][30]['players'][0]['position']=[20,10]
    # Rect width is deliberately misleading. Inverse homography makes this
    # small plot displacement a large pixel jump, requiring investigation.
    source={'avatar_diameter_px':18,'registration':{'rect':[0,0,1,1],
        'homography':[[.02,0,0],[0,2,0],[0,0,1]]}}
    assert 'unrealistic_source_jump' in schedule_bundle(b,source)[0][0]['reasons']
    with pytest.raises(ValueError,match='Singular'):
        pixel_transform({'homography':[[0,0,0]]*3})
    with pytest.raises(ValueError,match='Homography'):
        pixel_transform({'rect':[0,0,400,400]})
    assert pixel_transform({'rect':[10,20,400,200],'legacy_rect_only':True})([50,50])==(210,120)


def test_stage2_initialization_bridge_preserves_death_and_named_changes():
    b=bundle()
    for i,f in enumerate(b['frames']):
        f['players'][0].update(position=None,position_source=None,
            life_segment_id=None if i<20 else 'one' if i<50 else 'two')
    ordinary,_=schedule_bundle(b,SOURCE,expand_missing_anchors=True)
    stage2,_=schedule_bundle(b,SOURCE,expand_missing_anchors=True,bridge_initial_unknown=True)
    spans=lambda ws:[(a['segment_start_video_ms'],a['segment_end_video_ms']) for w in ws for a in w['action_ranges']]
    assert spans(ordinary)==[(0,2000),(2000,5000),(5000,10000)]
    assert spans(stage2)==[(0,5000),(5000,10000)]
    assert stage2[0]['action_ranges'][0]['initialization_bridge']
    b['frames'][10]['players'][0]['life_state']='dead'
    assert spans(schedule_bundle(b,SOURCE,expand_missing_anchors=True,bridge_initial_unknown=True)[0])==[
        (0,1000),(1100,5000),(5000,10000)]


def test_single_native_unknown_triggers_residual_without_persistence():
    b=bundle();b['frames'][10]['players'][0].update(position=None,position_source=None)
    ws,_=schedule_bundle(b,SOURCE)
    assert ws[0]['action_ranges'][0]['reasons']==['unresolved_position']


def test_stage2_absent_id_does_not_erase_explicit_scope():
    b=bundle()
    for i,f in enumerate(b['frames']):
        f['players'][0].update(position=None,position_source=None,
            life_segment_id='one' if i<20 else None if i<40 else 'two')
    ws,_=schedule_bundle(b,SOURCE,expand_missing_anchors=True,bridge_initial_unknown=True)
    actions=[a for w in ws for a in w['action_ranges']]
    assert [(a['segment_start_video_ms'],a['segment_end_video_ms']) for a in actions]==[(0,4000),(4000,10000)]


def test_halfopen_end_is_actual_next_pts_with_variable_intervals():
    b=bundle(5)
    for f,t in zip(b['frames'],[0,10,20,21,100]):f['video_ms']=t
    b['frames'][2]['players'][0].update(position=None,position_source=None)
    b['frames'][3]['players'][0]['life_segment_id']='different'
    ws,_=schedule_bundle(b,SOURCE,expand_missing_anchors=True)
    a=ws[0]['action_ranges'][0]
    assert a['end_video_ms']==a['segment_end_video_ms']==21
    assert 21 not in ws[0]['native_pts']
