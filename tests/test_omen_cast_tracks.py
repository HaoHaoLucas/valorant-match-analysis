import copy

import numpy as np
import pytest

from src.vod_enrichment.omen_cast_tracks import NativeTracker, cast_edges, requests, search_windows
from src.vod_enrichment import omen_cast_instances as new
from tests.test_omen_instances import packet, point


def hit(x, y=50, roots=('c1',), colour='red'):
    return dict(x=x, y=y, colour=colour, score=.8, root_cast_ids=list(roots))


def sequence(gap=False, stop=True):
    tracker = NativeTracker(1000/60)
    for i in range(9):
        tracker.update(i*1000/60, [] if gap and i==4 else [hit(10+i*2)])
    if stop:
        for i in range(9, 30):
            tracker.update(i*1000/60, [hit(26)])
    return tracker.close()


def test_short_native_movement_is_not_removed_by_200ms_gate():
    tracks = sequence(stop=False)
    assert len(tracks)==1 and len(tracks[0]['samples'])==9
    assert tracks[0]['samples'][-1]['video_ms'] < 200
    assert not tracks[0].get('stop')


def test_native_stop_requires_sustained_plateau():
    track = sequence()[0]
    assert track['stop']['center_px']==[26,50]
    assert track['stop']['support_end_ms']-track['stop']['video_window_ms'][1]>=300


def test_gap_is_not_interpolated_and_cannot_be_complete():
    track=sequence(gap=True)[0]
    assert len(track['gaps'])==1
    assert all(abs(p['video_ms']-4000/60)>.01 for p in track['samples'])
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100])
    edge=cast_edges(track,[item],{'A':'red'})[0]
    assert edge['basis']=='flight_partial' and edge['confidence']=='supported'


def test_nonlive_break_and_long_gap_do_not_join():
    t=NativeTracker(1000/60)
    for ms,x in [(0,10),(17,12),(34,14)]:t.update(ms,[hit(x)])
    t.update(51,[],False)
    for ms,x in [(68,18),(85,20),(102,22)]:t.update(ms,[hit(x)])
    t.update(250,[hit(26)])
    tracks=t.close()
    assert len(tracks)==2 and tracks[0]['end_reason']=='not_live'


def test_competing_markers_break_without_greedy_identity_swap():
    t=NativeTracker(1000/60)
    for ms,x in [(0,10),(17,12),(34,14)]:t.update(ms,[hit(x)])
    t.update(51,[hit(15),hit(17)])
    t.update(68,[hit(17),hit(19)])
    t.update(85,[hit(19),hit(21)])
    tracks=t.close()
    assert len(tracks)==1 and tracks[0]['ambiguous']


def test_wrong_colour_rejected_unknown_colour_retained_low():
    track=sequence()[0]
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100])
    assert cast_edges(track,[item],{'A':'teal'})==[]
    assert cast_edges(track,[item],{})[0]['confidence']=='low'


def test_same_origin_casts_remain_competitors():
    track=sequence()[0];track['root_cast_ids']=['c1','c2']
    items=[dict(cast_id=c,origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100]) for c in ('c1','c2')]
    assert len(cast_edges(track,items,{'A':'red'}))==2


def artifact(packet, competing=False):
    return {'status':'available','fingerprint':'f','casts':[], 'tracks':[
        {'id':'track','center_plot_percent':[100,0], 'samples':[{'video_ms':12000},{'video_ms':13000}],
         'evidence':[], 'arrival_observation':{'semantics':'observed_marker_arrival_not_activation'},
         'edges':[{'cast_id':c,'basis':'flight_path','confidence':'supported','score':100000} for c in ('cast1','cast2') if c=='cast1' or competing]}]}


def test_parameters_only_change_estimates_not_native_assignment(packet):
    a=artifact(packet)
    one=new.derive(*packet,a)['rows'][0]
    packet[2]['speed_px_s']={'min':160,'median':200,'max':250}
    packet[2]['expansion_ms']=2500
    packet[2]['duration_ms']=16000
    two=new.derive(*packet,a)['rows'][0]
    assert one['track_ids']==two['track_ids']==['track']
    assert one['center_plot_percent']==two['center_plot_percent']
    assert one['confidence']==two['confidence']
    assert one['estimate']['start_ms']!=two['estimate']['start_ms']
    assert two['estimate']['end_ms']-two['estimate']['start_ms']==16000


def test_one_shared_track_for_two_casts_low_and_alternatives(packet):
    packet[0]['casts'].append({'id':'cast2','player_id':'two','ability_id':'dark-cover','action_ms':10})
    rows=new.derive(*packet,artifact(packet,True))['rows']
    selected=[r for r in rows if r['track_ids']]
    assert len(selected)==1 and selected[0]['confidence']=='low'
    assert selected[0]['association_alternatives']


def test_manual_position_precedes_track_and_legacy_is_explicit_low(packet):
    packet[0]['smoke_position_candidates']=[point('manual',xy=(90,0),manual=True,status='reviewed')]
    row=new.derive(*packet,artifact(packet))['rows'][0]
    assert row['basis']=='manual' and row['center_plot_percent']==[90,0]
    packet[0]['smoke_position_candidates']=[point('old',marker=True)]
    row=new.derive(*packet,{'status':'not_processed','tracks':[]})['rows'][0]
    assert row['basis']=='legacy_fallback' and row['confidence']=='low'


def test_stale_tracks_do_not_supply_position(packet):
    a=artifact(packet);a['status']='stale'
    assert new.derive(*packet,a)['rows'][0]['center_plot_percent'] is None


def test_no_parameters_keeps_native_position(packet):
    packet[2]['speed_px_s']=None
    row=new.derive(*packet,artifact(packet))['rows'][0]
    assert row['center_plot_percent']==[100,0] and row['estimate'] is None


def test_near_cast_is_retained_as_partial_not_full_flight():
    t=NativeTracker(1000/60)
    for i in range(23): t.update(i*1000/60,[hit(10+min(i,2))])
    tracks=t.close()
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100])
    assert not cast_edges(tracks[0],[item],{'A':'red'})
    tracks[0]['body_confirmation']={'video_ms':500,'preceding_absence_ms':450}
    edge=cast_edges(tracks[0],[item],{'A':'red'})[0]
    assert edge['basis']=='flight_partial' and edge['confidence']=='low'


def test_weak_stationary_candidate_has_no_motion_corroboration():
    t=NativeTracker(1000/60)
    for i in range(23): t.update(i*1000/60,[{**hit(10),'score':.52}])
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100])
    assert not cast_edges(t.close()[0],[item],{'A':'red'})


def test_partial_start_requires_backward_motion_towards_origin():
    track=sequence()[0]
    item=dict(cast_id='c1',origin_px=[-20,50],team='A',colour_votes=[],launch_window_ms=[-400,0])
    assert cast_edges(track,[item],{'A':'red'})[0]['basis']=='flight_partial'
    item['origin_px']=[-20,80]
    assert not cast_edges(track,[item],{'A':'red'})


def test_moving_roi_leaves_origin_and_preserves_track(monkeypatch):
    from src.vod_enrichment import omen_cast_tracks as m
    # Stub only the template matcher, retaining actual ROI placement and tracker.
    def detect(roi, template, score, *, detector=None):
        ys,xs=np.where(roi[:,:,0]==255)
        return [hit(float(x),float(y),roots=()) for x,y in zip(xs,ys)]
    monkeypatch.setattr(m,'candidates',detect)
    t=NativeTracker(1000/60)
    roots=[{'cast_id':'c1','origin_px':[20,50]}]
    for i in range(50):
        frame=np.zeros((150,220,3),np.uint8);frame[50,20+i*2,0]=255
        t.update(i*1000/60,m.local_candidates(frame,np.zeros((5,5)),roots,t.active))
    result=t.close()
    assert len(result)==1 and result[0]['samples'][-1]['x']==118
    assert result[0]['root_cast_ids']==['c1']


def test_search_windows_merge_once_and_separate_live_segments():
    items=[dict(cast_id='a',segment_id=0,start_ms=10,hard_end_ms=100),
           dict(cast_id='b',segment_id=0,start_ms=50,hard_end_ms=200),
           dict(cast_id='c',segment_id=1,start_ms=210,hard_end_ms=300)]
    windows=search_windows(items)
    assert len(windows)==2 and windows[0]['cast_ids']==['a','b']
    assert windows[0]['end_ms']==200


def test_alignment_error_maps_to_video_clock_and_clips(monkeypatch):
    from src.vod_enrichment import omen_cast_tracks as m
    monkeypatch.setattr(m,'rib_to_plot',lambda x,y,*args:[x,y])
    cfg={'minimap':{'rect':[10,20,415,415],'homography':np.eye(3).tolist()}}
    segment=dict(video_start_ms=1000,video_end_ms=21000,action_start_ms=0,action_end_ms=10000,error_ms=100)
    cast=dict(cast_id='c',cast_action_ms=2000,cast_pos_rib={'x':30,'y':50})
    row=requests([cast],cfg,[segment],{'bounds':{},'map_name':'test'})[0]
    assert row['origin_px']==[20,30] and row['launch_window_ms']==[4800,5200]
    assert row['start_ms']==4550 and row['initial_end_ms']==8700 and row['hard_end_ms']==13200
    cast['cast_action_ms']=9900
    row=requests([cast],cfg,[segment],{'bounds':{},'map_name':'test'})[0]
    assert row['hard_end_ms']==21000


def test_missing_origin_and_alignment_are_distinct():
    rows=requests([{'cast_id':'c','cast_action_ms':0}],{'minimap':{'rect':[0,0,10,10]}},[],{})
    assert set(rows[0]['diagnostics'])=={'missing_origin','missing_alignment'}


def test_unselected_cast_preserves_occupied_native_alternative(packet):
    packet[0]['casts'].append({'id':'cast2','player_id':'two','ability_id':'dark-cover','action_ms':10})
    rows=new.derive(*packet,artifact(packet,True))['rows']
    missing=next(r for r in rows if not r['track_ids'])
    assert missing['alternatives'][0]['reserved_by_other_cast']
    assert 'evidence_occupied' in missing['diagnostics']['reason_codes']


def test_repeated_same_position_with_separate_release_times_not_merged(packet):
    packet[0]['casts'].append({'id':'cast2','player_id':'one','ability_id':'dark-cover','action_ms':5000})
    a=artifact(packet);second=copy.deepcopy(a['tracks'][0]);second['id']='track2'
    second['samples']=[{'video_ms':17000},{'video_ms':18000}]
    second['edges'][0]['cast_id']='cast2';a['tracks'].append(second)
    rows=new.derive(*packet,a)['rows']
    assert [r['track_ids'] for r in rows]==[['track'],['track2']]


def test_legacy_evidence_cannot_reoccupy_native_endpoint(packet):
    packet[0]['casts'].append({'id':'cast2','player_id':'two','ability_id':'dark-cover','action_ms':10})
    packet[0]['smoke_position_candidates']=[point('old',casts=('cast2',),marker=True)]
    rows=new.derive(*packet,artifact(packet))['rows']
    assert rows[0]['basis']=='flight_path'
    assert rows[1]['status']=='missing_position' and rows[1]['basis'] is None


def test_preview_does_not_decode_and_default_gate_requires_fingerprint(packet,monkeypatch,tmp_path):
    from src.vod_enrichment import omen_instances as m
    candidate=new.derive(*packet,artifact(packet))
    monkeypatch.setattr(m,'parameters',lambda *args:packet[2])
    monkeypatch.setattr(m,'read_current',lambda path: {'enabled':True,'approved_fingerprints':{'270-m1:r1':'other'}} if path.name=='omen-cast-rollout.json' else packet[1])
    result=m.for_payload(packet[0],tmp_path,candidate=candidate)
    assert result['selection_mode']=='legacy_until_acceptance'
    monkeypatch.setattr(m,'read_current',lambda path: {'enabled':True,'selector_digest':candidate['selector_digest'],'approved_fingerprints':{'270-m1:r1':'f'}} if path.name=='omen-cast-rollout.json' else packet[1])
    assert m.for_payload(packet[0],tmp_path,candidate=candidate)['selection_mode']=='cast_anchored_accepted'


def test_reviewed_owner_without_manual_coordinate_cannot_be_overridden(packet):
    packet[0]['casts'].append({'id':'cast2','player_id':'two','ability_id':'dark-cover','action_ms':10})
    packet[0]['smoke_position_candidates']=[point('reviewed',casts=('cast2',),status='reviewed',marker=True)]
    rows=new.derive(*packet,artifact(packet,True))['rows']
    assert not rows[0]['track_ids'] and rows[1]['track_ids']==['track']


@pytest.mark.parametrize('reason',['not_live','ambiguous_branch'])
def test_body_after_interruption_cannot_establish_unique_endpoint(packet,reason):
    a=artifact(packet);a['tracks'][0]['end_reason']=reason
    assert new.derive(*packet,a)['rows'][0]['center_plot_percent'] is None


def test_alignment_and_coordinate_fingerprint_invalidate_cached_tracks(tmp_path,monkeypatch):
    import json
    from src.vod_enrichment import omen_cast_tracks as m,store
    payload={'map_id':'270-m1','round_num':1}
    folder=store.round_dir('270-m1',1,tmp_path);folder.mkdir(parents=True)
    (folder/'omen-cast-tracks.json').write_text(json.dumps({'fingerprint':'old','tracks':[{'id':'t'}]}),encoding='utf-8')
    monkeypatch.setattr(m,'input_signature',lambda *args:'new')
    assert m.current(payload,{},tmp_path)=={'status':'stale','tracks':[],'casts':[]}


def test_manual_undo_restores_automatic_path_without_mutating_track(packet):
    a=artifact(packet);saved=copy.deepcopy(a)
    packet[0]['smoke_position_candidates']=[point('manual',xy=(90,0),manual=True)]
    assert new.derive(*packet,a)['rows'][0]['confidence']=='low'
    packet[0]['smoke_position_candidates']=[]
    assert new.derive(*packet,a)['rows'][0]['basis']=='flight_path'
    assert a==saved


def test_occluded_weak_start_becomes_supported_without_claiming_complete():
    track=sequence()[0]
    for p in track['samples']:p['x']+=30
    track['samples'][0]['score']=.54
    track['stop']['center_px'][0]+=30
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-400,100])
    e=cast_edges(track,[item],{'A':'red'})[0]
    assert e['confidence']=='supported' and e['basis']=='flight_partial' and e['near_origin_occlusion']


def test_recovery_follows_prediction_outside_origin_and_requires_three_frames():
    t=NativeTracker(1000/60)
    for i in range(15):t.update(i*1000/60,[hit(10+2*i)])
    t.update(383.333,[hit(56,roots=())])
    assert t.active[0]['recovery_pending']==2
    t.update(400,[hit(58,roots=())]);t.update(416.667,[hit(60,roots=())])
    assert t.active[0]['recovery_pending']==0 and len(t.active[0]['recoveries'])==1
    for i in range(26,49):t.update(i*1000/60,[hit(60,roots=())])
    track=t.close()[0]
    item=dict(cast_id='c1',origin_px=[10,50],team='A',colour_votes=[],launch_window_ms=[-100,100])
    assert cast_edges(track,[item],{'A':'red'})[0]['confidence']=='low'


def test_recovery_beyond_250ms_cannot_reuse_identity():
    t=NativeTracker(1000/60)
    for i in range(6):t.update(i*1000/60,[hit(10+i*2)])
    t.update(350,[hit(52,roots=())])
    assert not t.active and t.finished[0]['end_reason']=='detection_gap'


def test_body_with_other_skill_competition_is_only_an_alternative(packet):
    p=point('body');p['appearance']={'video_window_ms':{'earliest_ms':12400,'latest_ms':12500}}
    p['compatible_ability_ids']=['dark-cover','cove']
    packet[0]['smoke_position_candidates']=[p]
    packet[0]['casts'].append(dict(id='cove1',player_id='two',ability_id='cove',action_ms=0))
    row=new.derive(*packet,{'status':'available','tracks':[]})['rows'][0]
    assert row['basis']=='legacy_fallback'
    assert row['alternatives'][0]['reason']=='other_ability_competition'


def test_resolved_native_cast_never_calls_legacy_derive(packet,monkeypatch):
    from src.vod_enrichment import omen_instances as legacy
    def fail(*args):raise AssertionError('legacy matcher called for resolved native cast')
    monkeypatch.setattr(legacy,'derive',fail)
    assert new.derive(*packet,artifact(packet))['rows'][0]['track_ids']==['track']


def test_rollout_requires_source_and_engineering_proof_then_promotes():
    from src.vod_enrichment.omen_cast_report import rollout_decision
    regression={'raw_center_hits':15,'selected_center_hits':14,'owner_counts':{'correct':14}}
    source={'exhaustive_cast_audit_complete':True,'readable_blind_casts':10,'new_undegraded_wrong_owners':0}
    fp={'270-m1:r2':'f'}
    proof={'passed':True,'selector_digest':new.selector_digest(),'track_fingerprints':fp}
    assert rollout_decision(True,57,regression,source,{'available':72},proof,fp)['enabled']
    corrected={'selected_center_hits':13,'owner_counts':{'correct':13}}
    assert not rollout_decision(True,57,regression,source,{'available':72},proof,fp,corrected)['enabled']
    source['exhaustive_cast_audit_complete']=False
    assert not rollout_decision(True,57,regression,source,{'available':72},proof,fp)['enabled']
    source['exhaustive_cast_audit_complete']=True;proof['selector_digest']='old'
    assert not rollout_decision(True,57,regression,source,{'available':72},proof,fp)['enabled']


def test_two_frame_gap_requires_under_five_percent_missing():
    from src.vod_enrichment.omen_cast_tracks import gap_quality
    track={'samples':[{}]*50,'gaps':[[0,50]]}
    assert gap_quality(track,1000/60)[0]
    track['samples']=[{}]*20
    assert not gap_quality(track,1000/60)[0]


def test_position_migration_preserves_display_but_yields_to_changed_association(packet):
    from src.vod_enrichment import omen_instances as legacy
    packet[0]['casts'].append(dict(id='cast2',player_id='two',ability_id='dark-cover',action_ms=100))
    p=point('manual',casts=('cast2',),manual=True)
    packet[0]['smoke_position_candidates']=[p]
    packet[0]['manual_cast_bindings']={'manual':{'cast_id':'cast1',
        'association_digest':legacy.digest(['inferred',['cast2']])}}
    rows=new.derive(*packet,{'status':'available','tracks':[]})['rows']
    assert rows[0]['basis']=='manual' and rows[0]['confidence']=='low'
    assert rows[1]['basis']!='manual'
    p['association']['status']='reviewed'
    rows=new.derive(*packet,{'status':'available','tracks':[]})['rows']
    assert rows[1]['basis']=='manual' and rows[1]['confidence']=='reviewed'
    assert rows[0]['basis']!='manual'
