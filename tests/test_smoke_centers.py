import copy
import cv2
import numpy as np
from src.vod_enrichment.smoke_centers import detect
from src.vod_enrichment.omen_positions import associate_body, associate_marker, merge_markers


def disc():
    frame=np.full((100,100,3),120,np.uint8)
    cv2.circle(frame,(50,50),13,(75,75,75),-1)
    return cv2.GaussianBlur(frame,(3,3),.7)


def test_unseeded_disc_and_coloured_avatar_and_map_edges():
    hits=detect(disc());assert any(np.linalg.norm(np.array([h['x'],h['y']])-50)<2 for h in hits)
    assert not detect(np.full((100,100,3),100,np.uint8))
    avatar=disc();cv2.circle(avatar,(50,50),9,(30,220,80),-1)
    assert not detect(avatar)
    assert not detect(disc(),np.ones((100,100),dtype=bool))


def test_partial_coloured_occlusion_yields_center_not_a_measured_contour():
    frame=np.full((100,100,3),120,np.uint8)
    cv2.circle(frame,(50,50),13,(75,75,75),-1)
    cv2.rectangle(frame,(50,35),(68,49),(50,80,180),-1)
    hits=detect(cv2.GaussianBlur(frame,(3,3),.7))
    assert any(np.linalg.norm(np.array([h['x'],h['y']])-50)<3 for h in hits)
    assert all('radius' not in h and 'contour' not in h for h in hits)


def body():
    return {'id':'body','legacy_ids':[],'alignment_version':'v1','samples':[
        {'video_ms':1000,'point':[20,30]},{'video_ms':1400,'point':[20,30]}],
        'supporting_path_ids':[], 'association':{'status':'unknown','candidate_cast_ids':[]},'compatible_ability_ids':['dark-cover','cove']}


def path(ids, status='inferred'):
    return {'id':'path','alignment_version':'v1','samples':[{'video_ms':800,'point':[20,30]}],
            'association':{'status':status,'candidate_cast_ids':ids}}


def test_same_player_multiple_casts_and_opposing_omen():
    casts=[{'id':'a','player_id':'p','ability_id':'dark-cover'},
           {'id':'b','player_id':'p','ability_id':'dark-cover'},
           {'id':'c','player_id':'q','ability_id':'dark-cover'}]
    flight={'status':'processed','records':[path(['a','b'],'ambiguous')],
            'diagnostics':[{'id':'path','player_id':'p'}]}
    r=associate_body(body(),flight,casts,[])
    assert r['association']['status']=='inferred' and r['association']['candidate_cast_ids']==['a','b']
    flight['records'][0]['association']['candidate_cast_ids']=['a','c']
    assert associate_body(body(),flight,casts,[])['association']['status']=='ambiguous'
    flight['status']='stale'
    assert associate_body(body(),flight,casts,[])['association']['status']=='unknown'


def test_nearest_time_without_source_path_never_assigns_owner():
    assert associate_body(body(),{},[{'id':'only','player_id':'p','ability_id':'dark-cover'}],[])['association']['status']=='unknown'
    flight={'status':'processed','records':[path(['only'])]}
    flight['records'][0]['samples'][0]['point']=[50,50]
    assert associate_body(body(),flight,[],[])['association']['status']=='unknown'


def test_marker_body_alias_requires_one_to_one_continuity():
    m=body();m['id']='marker';m['samples'][0]['video_ms']=400;m['samples'][-1]['video_ms']=800
    merged=merge_markers([m],[body()]);assert len(merged)==1 and merged[0]['id']=='marker' and 'body' in merged[0]['legacy_ids']
    later=body();later['samples'][0]['video_ms']=2000
    assert len(merge_markers([m],[later]))==2
    overlap=copy.deepcopy(m);overlap['id']='other'
    assert len(merge_markers([m,overlap],[body()]))==3


def test_round_colour_swap_unknown_and_same_owner_multiple_releases():
    row=body();row['association']['candidate_cast_ids']=['a','b','c']
    casts=[{'id':i,'player_id':p,'ability_id':'dark-cover'} for i,p in [('a','p'),('b','p'),('c','q')]]
    players=[{'player_id':'p','team':'A'},{'player_id':'q','team':'B'}]
    calibration={'status':'calibrated','team_to_colour':{'A':'red','B':'teal'}}
    result=associate_marker(copy.deepcopy(row),'red',calibration,casts,players)
    assert result['association']['candidate_cast_ids']==['a','b'] and result['association']['status']=='inferred'
    calibration['team_to_colour']={'A':'teal','B':'red'}
    assert associate_marker(copy.deepcopy(row),'red',calibration,casts,players)['association']['candidate_cast_ids']==['c']
    assert associate_marker(copy.deepcopy(row),'red',{},casts,players)['association']['status']=='unknown'


def test_unknown_path_is_not_opposing_identity_and_shared_candidates_resolve():
    marker=body();marker['id']='marker'
    marker['samples'][0]['video_ms']=400;marker['samples'][-1]['video_ms']=800
    marker['association']={'status':'inferred','candidate_cast_ids':['a'],'reason':'calibrated source marker'}
    for previous in ([],['a'],['a','other']):
        candidate=body();candidate['supporting_path_ids']=['unassigned-path']
        candidate['association']={'status':'ambiguous' if previous else 'unknown',
                                  'candidate_cast_ids':previous,'reason':'unresolved path'}
        result=merge_markers([copy.deepcopy(marker)],[candidate])[0]
        assert result['association']['status']=='inferred'
        assert result['association']['candidate_cast_ids']==['a']
    candidate=body();candidate['supporting_path_ids']=['opposing-path']
    candidate['association']={'status':'inferred','candidate_cast_ids':['other'],'reason':'opposing identity'}
    result=merge_markers([marker],[candidate])[0]
    assert result['association']['status']=='ambiguous'
    assert result['association']['candidate_cast_ids']==['a','other']
