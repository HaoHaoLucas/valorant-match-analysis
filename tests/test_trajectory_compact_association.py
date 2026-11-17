import copy
import pytest
from src.vod_enrichment.trajectory_compact_association import (
    anonymize_candidates,grounded_tracking,apply_native_barriers,cut_graph_edges)
from src.vod_enrichment.trajectory_association_graph import build_graph,solve_graph,materialize_tracking

ROSTER=[dict(player_uid=f'p{i}') for i in range(10)]


def sample(t,xy,track='native',**extra):
    return dict(candidate_id=f'{track}:{t}',round_uid='r',video_ms=t,position=xy,
                track_id=track,usable_for_position=True,**extra)


def test_all_old_binding_and_seed_hints_removed_recursively_without_touching_geometry():
    rows=[sample(0,[5,6],player_uid='old',candidate_uids=['old'],anchor={'player_uid':'old'},
        provenance={'identity_status':'confirmed','player_uids':{'query':'old'},
            'checkpoint_sha256':'tracker','registration':{'method':'native'},'old':{'candidate_uids':['old']}})]
    before=copy.deepcopy(rows)
    clean=anonymize_candidates(rows)
    assert rows==before
    assert clean[0]['position']==[5,6] and clean[0]['usable_for_position']
    assert 'player_uid' not in clean[0] and 'candidate_uids' not in clean[0] and 'anchor' not in clean[0]
    assert clean[0]['provenance']=={'checkpoint_sha256':'tracker','registration':{'method':'native'},'old':{}}
    graph=build_graph(clean,ROSTER)
    assert not graph['nodes'][0]['soft_identity_hints']


def test_group_membership_never_silently_flattened_or_imported():
    with pytest.raises(ValueError,match='Grouped'):
        anonymize_candidates([sample(0,[5,6],group_id='g',member_uids=['p0','p1'],group_evidence_ids=['old'])])


def test_ungrounded_or_foreign_uid_evidence_cannot_publish_solver_paths():
    anchors=[dict(evidence_id='new-veto',player_uid='p0')]
    rows=[dict(candidate_id='ungrounded',player_uid='p0',provenance={}),
          dict(candidate_id='old',player_uid='p0',provenance={'identity_machine_evidence_ids':['old']}),
          dict(candidate_id='wrong-player',player_uid='p1',provenance={'identity_machine_evidence_ids':['new-veto']}),
          dict(candidate_id='grounded',player_uid='p0',provenance={'identity_machine_evidence_ids':['new-veto']})]
    kept,rejected=grounded_tracking(rows,anchors)
    assert [r['candidate_id'] for r in kept]==['grounded'] and len(rejected)==3
    assert not kept[0]['human_confirmed'] and kept[0]['provenance']['identity_uncertainty']=='compact_machine_path_hypothesis'


def test_real_graph_backward_machine_evidence_and_unanchored_solver_filter():
    pytest.importorskip('ortools')
    candidates=[sample(0,[10,10],'early'),sample(50,[10.1,10],'early'),
                sample(100,[10.2,10],'later'),sample(100,[90,90],'ungrounded')]
    anchor=dict(source='machine_observation',evidence_id='new-detection',player_uid='p0',
        round_uid='r',video_ms=100,candidate_id='later:100',position=[10.2,10],human_confirmed=False)
    graph=build_graph(candidates,ROSTER,anchors=[anchor])
    solved=solve_graph(graph,top_k=1,time_limit_s=2)
    assert solved['solutions']
    rows,_=materialize_tracking(graph,solved['solutions'][0])
    grounded,rejected=grounded_tracking(rows,[anchor])
    assert any(r['video_ms']==0 and r['player_uid']=='p0' for r in grounded)
    assert all(r['provenance']['identity_machine_evidence_ids']==['new-detection'] for r in grounded)
    assert any(r['candidate_id'].startswith('ungrounded') for r in rejected)
    first=next(r for r in grounded if r['video_ms']==0)
    assert first['provenance']['identity_machine_anchor_pts_ms']==[100]
    assert not first['provenance']['identity_human_confirmed_at_this_pts']


def test_invalid_native_cut_breaks_paths_and_graph_edges():
    candidates=[sample(0,[10,10]),sample(50,[10,10]),sample(100,[10,10])]
    barriers=apply_native_barriers(candidates,[dict(round_uid='r',video_ms=50,cut=True)])
    assert not candidates[1]['usable_for_position']
    graph=build_graph(candidates,ROSTER)
    assert graph['edges']
    removed=cut_graph_edges(graph,barriers)
    assert removed and not graph['edges']


def test_raw_direct_anchor_filter_excludes_previously_propagated_labels():
    from src.vod_enrichment.trajectory_compact_association import direct_anchor_bundle
    from src.vod_enrichment.trajectory_association_graph import machine_observation_anchors
    bundle=dict(observations=[],states=[])
    for t,did in [(0,'propagated'),(200,'actual-clear')]:
        bundle['observations'].append(dict(round_uid='r',video_ms=t,view_valid=True,
            detections=[dict(detection_id=did,center_plot=[10,10])]))
        bundle['states'].append(dict(round_uid='r',video_ms=t,players=[dict(player_uid='p0',
            life_state='alive',obs_status='observed',identity_status='assigned',position=[10,10],detection_ids=[did])]))
    direct={'propagated':dict(player_uid=None,strong_agent=None),
            'actual-clear':dict(player_uid='p0',strong_agent='veto')}
    classifications={did:dict(video_ms=t,geometry_eligible=True,readability_probability=.99,
        identity_probabilities={'veto':.99,'non_player':.01}) for t,did in [(0,'propagated'),(200,'actual-clear')]}
    roster=[dict(player_uid='p0',agent='veto',team_uid='A')]
    policy=dict(score_threshold=.9,margin_threshold=.2,readability_threshold=.8)
    filtered,counts=direct_anchor_bundle(bundle,direct,classifications,roster,policy)
    assert bundle['states'][0]['players'][0]['detection_ids']==['propagated']
    assert not filtered['states'][0]['players'][0]['detection_ids']
    anchors=machine_observation_anchors(filtered,[sample(0,[10,10]),sample(200,[10,10])])
    assert [a['evidence_id'] for a in anchors]==['actual-clear']
    assert anchors[0]['video_ms']==200
    assert counts=={'propagated_or_nonclear_detection_ids_excluded':1,'raw_direct_detection_ids_kept':1}
    classifications['actual-clear']['readability_probability']=.1
    filtered,_=direct_anchor_bundle(bundle,direct,classifications,roster,policy)
    assert not machine_observation_anchors(filtered,[sample(200,[10,10])])


def test_temporal_rejection_cannot_erase_raw_direct_anchor():
    from src.vod_enrichment.trajectory_compact_association import states_with_identity, direct_anchor_bundle
    bundle=dict(observations=[dict(round_uid='r',video_ms=200,view_valid=True,
        detections=[dict(detection_id='clear',center_plot=[10,10])])],
        states=[dict(round_uid='r',video_ms=200,players=[dict(player_uid='p0',life_state='alive',
            identity_status='unassigned',detection_ids=[],position=None,obs_status='unknown')])])
    direct={'clear':dict(player_uid='p0',strong_agent='veto')}
    raw={'clear':dict(video_ms=200,geometry_eligible=True,readability_probability=.99,
        identity_probabilities={'veto':.99,'non_player':.01})}
    roster=[dict(player_uid='p0',agent='veto',team_uid='A')]
    policy=dict(score_threshold=.9,margin_threshold=.2,readability_threshold=.8)
    filtered,counts=direct_anchor_bundle(states_with_identity(bundle,direct),direct,raw,roster,policy)
    assert filtered['states'][0]['players'][0]['detection_ids']==['clear']
    assert counts['raw_direct_detection_ids_kept']==1
    assert bundle['states'][0]['players'][0]['detection_ids']==[]


def test_display_provenance_reduction_never_changes_positions_or_full_evidence():
    from src.vod_enrichment.trajectory_compact_association import display_reconstruction
    original=dict(provenance={'source':'frozen'},frames=[dict(frame_id='f',video_ms=0,players=[
        dict(player_uid='p0',position=[10,20],position_source='tracked',uncertainty={'basis':'uncalibrated'},
            observation_ids=['native-position'],life_state='unknown',
            provenance={'identity_machine_evidence_ids':['a','b'],'evidence_ids':['position-a']})])])
    before=copy.deepcopy(original)
    display=display_reconstruction(original)
    assert original==before
    row=display['frames'][0]['players'][0]
    assert {k:v for k,v in row.items() if k!='provenance'}=={k:v for k,v in original['frames'][0]['players'][0].items() if k!='provenance'}
    assert row['provenance']['identity_machine_evidence_count']==2
    assert display['provenance']['display_only_reduced_provenance']


def test_sparse_candidate_gap_still_splits_at_invalid_observation_or_declared_span():
    for facts,spans in [([dict(round_uid='r',video_ms=100,view_valid=False)],[]),
                        ([],[dict(round_uid='r',start_ms=90,end_ms=110)])]:
        candidates=[sample(50,[10,10]),sample(150,[10,10])]
        barriers=apply_native_barriers(candidates,facts,invalid_spans=spans)
        assert all(r['usable_for_position'] for r in candidates)
        assert candidates[0]['track_id']!=candidates[1]['track_id']
        graph=build_graph(candidates,ROSTER)
        assert len(graph['nodes'])==2 and graph['edges']
        assert cut_graph_edges(graph,barriers) and not graph['edges']


def test_declared_span_is_half_open_and_blocks_interior_candidate():
    candidates=[sample(50,[10,10]),sample(100,[10,10]),sample(150,[10,10])]
    apply_native_barriers(candidates,[],invalid_spans=[dict(round_uid='r',start_ms=90,end_ms=150)])
    assert not candidates[1]['usable_for_position'] and candidates[2]['usable_for_position']
