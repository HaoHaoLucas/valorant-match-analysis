import copy

import pytest

from src.vod_enrichment.trajectory_path_fusion import (
    bend, index_proposals, layer, optimize, select,
)


def proposal(t, x, arm='detector', uid='p'):
    provenance=dict(method='cotracker_dual_anchor_consensus',chunk_overlap_consensus=True,
                    anchor_source='frozen_current_raw_direct')
    if arm=='detector':
        provenance=dict(evidence_id=f'd:{t}:{uid}',identity_binding=dict(
            player_uid=uid,candidate_uid=uid,score=.99,margin=.9,strong_agent='omen'))
    return dict(round_uid='r',video_ms=t,player_uid=uid,position=[x,0.],provenance=provenance)


def inputs():
    frames=[]
    for t in (0.,100.,200.,300.):
        state=dict(player_uid='p',position=[5.,0.],position_source='tracked',
                   life_state='unknown',life_segment_id=None,conditional_alive=True,
                   identity_status='assigned',observation_ids=[],provenance={})
        frames.append(dict(round_uid='r',video_ms=t,view_valid=True,
                           validity=dict(layout_valid=True,registration_valid=True),players=[state]))
    doc=dict(roster=[dict(player_uid='p')],frames=frames)
    windows=[dict(round_uid='r',window_id='w',native_pts=[f['video_ms'] for f in frames])]
    detector=index_proposals([proposal(t,0.) for t in (0.,100.,200.,300.)])
    tracker=index_proposals([proposal(t,.1,'tracker') for t in (0.,100.,200.,300.)])
    return doc,windows,detector,tracker


def test_fusion_discrete_positions_no_mutation_no_life_or_source_promotion():
    args=inputs(); before=copy.deepcopy(args)
    result,audit=optimize(*args)
    assert args==before and audit['slots']==4
    assert len(result['fusion'])==4
    assert all(p['position'] in ([0.,0.],[.1,0.]) for p in result['fusion'])
    assert all(p['provenance']['position_source_preserved']=='tracked' and
               p['provenance']['conditional_alive_preserved'] is True for p in result['fusion'])


@pytest.mark.parametrize('kind',['prior_only','null','unknown','dead','invalid','observed','human'])
def test_forbidden_or_fixed_cells_never_edited(kind):
    doc,windows,d,t=inputs()
    for f in doc['frames']:
        s=f['players'][0]
        if kind in ('prior_only','unknown'):s['position_source']=kind
        if kind=='null':s['position']=None
        if kind=='dead':s['life_state']='dead'
        if kind=='invalid':f['view_valid']=False
        if kind=='observed':s.update(position_source='observed',observation_ids=['direct'])
        if kind=='human':s['provenance']['human_confirmed']=True
    assert all(not p for p in optimize(doc,windows,d,t)[0].values())


@pytest.mark.parametrize('barrier',['life','death','cut','round','conditional','longgap'])
def test_temporal_barriers_split_segments(barrier):
    doc,w,d,t=inputs();f=doc['frames'][2];s=f['players'][0]
    if barrier=='life':s['life_segment_id']='revived'
    if barrier=='death':s['life_state']='dead'
    if barrier=='cut':f['validity']={'cut':True}
    if barrier=='round':f['round_uid']='r2'
    if barrier=='conditional':s['conditional_alive']=False
    if barrier=='longgap':
        f['video_ms']=9000.;w[0]['native_pts'][2]=9000.
    _,audit=optimize(doc,w,d,t)
    assert audit['segments']>=2


def test_disconnected_group_regions_filter_proposals_without_hull_or_average():
    doc,w,d,t=inputs();f=doc['frames'][0];s=f['players'][0]
    s.update(position_source='group_shared',uncertainty=dict(regions=[
        [[-2,-1],[-1,-1],[-1,1],[-2,1]],[[1,-1],[2,-1],[2,1],[1,1]]]))
    assert len(layer(f,s,d,t))==1
    _,audit=optimize(doc,w,d,t)
    assert audit['group_geometry_rejected_detector']==1
    assert audit['group_geometry_rejected_tracker']==1


def test_no_missing_pts_imputation_or_extrapolation_and_same_gate_controls():
    doc,w,d,t=inputs()
    d={k:v for k,v in d.items() if k[1]==100.}
    result,_=optimize(doc,w,d,{})
    assert all({p['video_ms'] for p in values} <= {100.} for values in result.values())
    doc['frames'][1]['players'][0].update(position_source='observed',observation_ids=['direct'])
    assert all(not x for x in optimize(doc,w,d,{})[0].values())


def test_duplicate_cells_rejected_evidence_collision_quarantined_but_overlap_allowed():
    p=proposal(0.,0.)
    with pytest.raises(ValueError):index_proposals([p,p])
    q=proposal(0.,0.,uid='q');q['provenance']['evidence_id']=p['provenance']['evidence_id']
    assert not index_proposals([p,q])
    q['provenance']['evidence_id']='distinct'
    assert len(index_proposals([p,q]))==2


def test_identity_mismatch_and_unverified_tracker_proposal_rejected():
    doc,w,d,t=inputs();f=doc['frames'][0];s=f['players'][0]
    d['r',0.,'p']['provenance']['identity_binding']['candidate_uid']='other'
    t['r',0.,'p']['provenance']['chunk_overlap_consensus']=False
    assert len(layer(f,s,d,t))==1


def candidate(x,y=0.,cost=0.):return dict(position=[x,y],arm='baseline',emission=cost)


def test_correct_dt_constant_velocity_turns_and_bounded_jump_cost():
    assert bend(candidate(0),candidate(1),candidate(3),1.,2.)==0
    assert bend(candidate(0),candidate(1),candidate(1,1),.1,.1)<=.7
    layers=[[candidate(0)],[candidate(20,10)] , [candidate(50,30)]]
    assert [p['position'] for p in select(layers,[0.,16.,32.])]==[[0,0.],[20,10],[50,30]]
    with pytest.raises(ValueError):select(layers,[0.,0.,20.])


def test_second_order_path_can_reject_local_jitter_without_averaging():
    layers=[[candidate(0)], [candidate(0,cost=.1),dict(position=[.4,0.],arm='detector',emission=0.)], [candidate(0)]]
    assert select(layers,[0.,100.,200.])[1]['position']==[0,0.]
    assert select(layers,[0.,100.,200.],'no-temporal')[1]['position']==[.4,0.]


def test_single_source_control_does_not_consume_other_source_disagreement():
    doc,w,d,t=inputs()
    first=optimize(doc,w,d,t)[0]
    for p in t.values():p['position']=[90.,90.]
    second=optimize(doc,w,d,t)[0]
    assert first['detector-only']==second['detector-only']


@pytest.mark.parametrize('kind',['missing_layout','missing_registration','out_of_map'])
def test_incomplete_validity_and_out_of_map_baselines_are_not_editable(kind):
    doc,w,d,t=inputs()
    for f in doc['frames']:
        if kind=='out_of_map':f['players'][0]['position']=[101.,0.]
        elif kind=='missing_layout':f['validity'].pop('layout_valid')
        else:f['validity'].pop('registration_valid')
    assert all(not x for x in optimize(doc,w,d,t)[0].values())


def test_window_boundary_context_is_fixed_and_no_outside_proposals_are_used():
    doc,w,d,t=inputs();w[0]['native_pts']=[100.,200.]
    result,audit=optimize(doc,w,d,t)
    assert audit['fixed_boundary_context_cells']==2
    assert all({p['video_ms'] for p in values}<={100.,200.} for values in result.values())
    doc['frames'][0]['view_valid']=False
    assert optimize(doc,w,d,t)[1]['fixed_boundary_context_cells']==1


def test_baseline_windows_keep_same_round_inputs_separate_and_validate_native_pts():
    import pytest
    from src.vod_enrichment.trajectory_path_fusion import baseline_windows

    doc = {'frames': [{'round_uid': 'r1', 'video_ms': 1}]}
    window = dict(baseline='a', round_uid='r1', native_pts=[1])
    other = dict(baseline='b', round_uid='r1', native_pts=[2])
    assert baseline_windows(doc, [window, other], 'a') == [window]
    with pytest.raises(ValueError, match='PTS'):
        baseline_windows(doc, [window, other], 'b')
    with pytest.raises(ValueError, match='round'):
        baseline_windows(doc, [dict(window, round_uid='r2')], 'a')


def test_refinement_failure_allows_retry_and_preserves_existing_receipt(tmp_path):
    import pytest
    from src.vod_enrichment.trajectory_path_fusion import staged_output

    target = tmp_path/'published'
    with pytest.raises(ValueError):
        with staged_output(target) as stage:
            (stage/'policy.json').write_text('incomplete')
            raise ValueError('baseline hash mismatch')
    assert not target.exists()
    with staged_output(target) as stage:
        (stage/'policy.json').write_text('complete')
    with pytest.raises(FileExistsError):
        with staged_output(target):
            pytest.fail('existing evidence must remain intact')
    assert (target/'policy.json').read_text() == 'complete'
