import copy
import pytest

from src.vod_enrichment import smoke_instances as inst, smoke_locations


def node(pid,start,center=50,epoch=1,track=None):
    obs=[dict(video_ms=t,action_ms=t,alignment_error_ms=1500,segment=0,
              center_native=[center,50],box=[center-10,40,center+10,60],
              confidence=.9,class_id=0,center_basis='box_center_estimate') for t in (start,start+100,start+200)]
    p={'id':pid,'kind':'point','map_asset_version':'map','alignment_version':'clock',
       'coordinate_space':'plot_percent','compatible_ability_ids':['dark-cover'],
       'position_basis':'smoke_body','landing_status':'body_supported','legacy_ids':[],
       'center_native':[center,50],'center_basis':'box_center_estimate','supporting_path_ids':[],
       'cast_link_status':'unresolved',
       'association':{'status':'unknown','candidate_cast_ids':['cast'],'reason':'fixture'},
       'quality':{'status':'candidate','method':'observed','score':0},
       'samples':[dict(video_ms=s['video_ms'],action_ms=s['action_ms'],alignment_error_ms=1500,
                       point=[center,50]) for s in obs],
       'evidence':[{'asset_id':'fixture','video_ms':s['video_ms'],'frame_ms':16.7} for s in obs]}
    return dict(id=pid,position=p,observations=obs,center=[center,50],track_id=track or pid,
                epoch=epoch,class_name='smoke_body',start=start,end=start+200,segment=0)


def frames(nodes):
    return sorted([dict(video_ms=s['video_ms'],valid=True,segment=0,hits=[s])
                   for n in nodes for s in n['observations']],key=lambda f:f['video_ms'])


def test_unique_continuous_fragments_merge_before_attribution():
    nodes=[node('a',0),node('b',300)]
    groups,joins,possible=inst.group_nodes(nodes,frames(nodes),['smoke_body'])
    assert len(groups)==1 and len(joins)==1 and not possible
    # Assignment or player changes do not drive visual grouping.
    nodes[1]['position']['association']['candidate_cast_ids']=['unrelated-cast']
    assert len(inst.group_nodes(nodes,frames(nodes),['smoke_body'])[0])==1


@pytest.mark.parametrize('change,reason',[
    ('missing','missing_or_multiple_detections'),('invalid','invalid_video'),
    ('epoch','cut_or_segment_change'),('long','long_gap_or_reactivation'),
    ('overlap','overlapping_observations')])
def test_visibility_breaks_and_reactivation_are_not_merged(change,reason):
    nodes=[node('a',0),node('b',300)]
    if change=='epoch':nodes[1]['epoch']=2
    if change=='long':nodes[1]=node('b',1000)
    if change=='overlap':nodes[1]=node('b',100)
    scanned=frames(nodes)
    if change in ('missing','invalid'):
        scanned.append(dict(video_ms=250,valid=change!='invalid',segment=0,hits=[]))
    groups,joins,possible=inst.group_nodes(nodes,scanned,['smoke_body'])
    assert len(groups)==2 and not joins and possible[0]['reason']==reason


def test_multiple_continuations_are_not_resolved_by_nearest_center():
    nodes=[node('a',0),node('b',300),node('c',310)]
    groups,joins,possible=inst.group_nodes(nodes,frames(nodes),['smoke_body'])
    assert len(groups)==3 and not joins
    assert any(p['reason']=='competing_continuations' for p in possible)


def test_transitive_center_drift_cannot_merge_different_locations():
    nodes=[node('a',0,50),node('b',300,54),node('c',600,58)]
    groups,joins,possible=inst.group_nodes(nodes,frames(nodes),['smoke_body'])
    assert len(groups)==2 and len(joins)==1
    assert any(p['reason']=='center_drift' for p in possible)


def grouped_payload():
    nodes=[node('a',0),node('b',300)]
    cfg={'video':{'fps':60},'minimap':{'homography':[[1,0,0],[0,1,0],[0,0,1]]}}
    group=inst.summarize_group(nodes,cfg)
    payload={'smoke_positions':[n['position'] for n in nodes],
             'coverage':{'smoke_instances':{'status':'available','groups':[group]},
                         'yolo_smoke':{'status':'available'}},
             'players':[{'player_id':'p','agent':'omen','team':'A'}],
             'casts':[{'id':'cast','ability_id':'dark-cover','player_id':'p','action_ms':-1000,'cast_pos_rib':None}]}
    return payload


def test_instance_matches_once_and_keeps_all_member_evidence_and_aliases():
    payload=grouped_payload();original=copy.deepcopy(payload)
    locations,casts=smoke_locations.derive(payload)
    assert locations['raw_position_count']==2 and locations['instance_count']==1
    r=locations['rows'][0]
    assert r['member_position_ids']==['a','b'] and r['legacy_ids']==['b']
    assert len(r['evidence'])==6 and r['source_video_window_ms']==[0,500]
    assert r['cast_id']=='cast' and casts[0]['position_ids']==['a']
    assert payload==original


def test_edit_delete_and_undo_do_not_overwrite_manual_corrections():
    payload=grouped_payload();original=copy.deepcopy(payload)
    payload['smoke_positions'][1]['samples'][0]['point']=[80,80]
    payload['smoke_positions'][1]['quality']['method']='manual'
    rows,meta=inst.matching_positions(payload)
    assert len(rows)==2 and meta['status']=='partial_review_conflict'
    assert rows[1]['samples'][0]['point']==[80,80]
    payload['smoke_positions'].pop()
    assert len(inst.matching_positions(payload)[0])==1
    assert len(inst.matching_positions(original)[0])==1


def test_stale_grouping_falls_back_to_source_records():
    payload=grouped_payload();payload['coverage']['smoke_instances']['status']='stale'
    rows,meta=inst.matching_positions(payload)
    assert len(rows)==2 and meta['status']=='stale'


def test_later_fragment_does_not_change_instance_cast_origin():
    payload=grouped_payload()
    p=payload['smoke_positions'][1];p['association']['candidate_cast_ids']=['later']
    payload['coverage']['smoke_instances']['groups'][0]['member_digests']['b']=inst.position_digest(p)
    payload['casts'].append(dict(payload['casts'][0],id='later',action_ms=400))
    rows,_=smoke_locations.derive(payload)
    assert rows['rows'][0]['cast_id']=='cast'


def test_reference_window_is_not_read_before_reference_freeze(tmp_path):
    from src.vod_enrichment import store
    store.atomic_json(tmp_path/'yolo/circle-trial/windows.json',{'windows':[{'id':'270-m1-r1'}]})
    with pytest.raises(ValueError,match='remains sealed'):inst.process('270-m1-r1',root=tmp_path)


def test_stale_grouping_blocks_automatic_matching_but_preserves_manual_assignment():
    payload=grouped_payload();payload['coverage']['smoke_instances']['status']='stale'
    rows,_=smoke_locations.derive(payload)
    assert all(r['cast_id'] is None for r in rows['rows'])
    payload['smoke_positions'][0]['association']['status']='reviewed'
    payload['smoke_positions'][0]['quality']['method']='manual'
    rows,_=smoke_locations.derive(payload)
    assert rows['rows'][0]['cast_id']=='cast'
