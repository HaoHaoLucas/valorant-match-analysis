from types import SimpleNamespace
import numpy as np
from src.vod_enrichment.trajectory_visual_trials import consensus_positions, eligible, transform, continuous_scope


def test_eligibility_preserves_invalid_and_dead_barriers():
    f={'view_valid':True,'validity':{'layout_valid':True,'registration_valid':True,'cut':False},'players':[{'player_uid':'a','life_state':'dead','position':[1,2]},{'player_uid':'b','life_state':'unknown','position':[1,2]}]}
    assert not eligible(f,'a')
    assert eligible(f,'b')
    assert not eligible(dict(f,view_valid=False),'b')
    assert not eligible(dict(f,validity=dict(f['validity'],cut=True)),'b')
    assert not eligible(dict(f,validity=dict(f['validity'],registration_valid=False)),'b')
    assert not eligible(dict(f,validity=dict(f['validity'],layout_valid=False)),'b')


def test_tracking_cannot_bridge_cut_death_or_revival_segment():
    import copy
    f={'round_uid':'r','view_valid':True,'validity':{'layout_valid':True,'registration_valid':True,'cut':False},'players':[{'player_uid':'a','life_state':'unknown','position':[1,2],'life_segment_id':None}]}
    assert continuous_scope([f,f],'a')
    for field,value in [('life_state','dead'),('life_segment_id','revived')]:
        bad=copy.deepcopy(f);bad['players'][0][field]=value
        assert not continuous_scope([f,bad,f],'a')
    bad=copy.deepcopy(f);bad['validity']['cut']=True
    assert not continuous_scope([f,bad,f],'a')
    assert not continuous_scope([f,dict(f,round_uid='r2')],'a')


def test_registration_roundtrip():
    r={'rect':[42,42,415,415],'homography':[[.24,0,-10],[0,.24,-10],[0,0,1]]}
    assert np.allclose(transform(transform([123,222],r),r,inverse=True),[123,222])


def test_consensus_requires_two_visible_agreeing_original_queries():
    q=[SimpleNamespace(player_uid='a'),SimpleNamespace(player_uid='a'),SimpleNamespace(player_uid='b')]
    rows=[SimpleNamespace(xy=[[1,2],[3,2],[1,2]],visible=[True,True,True]),
          SimpleNamespace(xy=[[1,2],[30,2],[1,2]],visible=[True,True,True]),
          SimpleNamespace(xy=[[1,2],[3,2],[1,2]],visible=[True,False,True])]
    assert consensus_positions(rows,q)==[{'a':[2,2]},{},{}]


def test_comparison_derivation_preserves_coordinates_and_raw_bytes(tmp_path):
    import hashlib,json
    from src.vod_enrichment.trajectory_visual_trials import normalize_patches
    baseline=tmp_path/'base.json'
    frame={'round_uid':'r','video_ms':1,'view_valid':True,'validity':{'layout_valid':True,'registration_valid':True,'cut':False},'players':[{'player_uid':'a','life_state':'unknown','position':[1,2],'position_source':'prior_only'}]}
    baseline.write_text(json.dumps({'frames':[frame]}))
    manifest=tmp_path/'windows.json'
    manifest.write_text(json.dumps({'windows':[{'round_uid':'r','baseline':str(baseline),'baseline_sha256':hashlib.sha256(baseline.read_bytes()).hexdigest(),'start_video_ms':0,'end_video_ms':10}]}))
    raw=tmp_path/'raw.jsonl';raw.write_text(json.dumps({'round_uid':'r','video_ms':1,'player_uid':'a','position':[3,4],'position_source':'observed','provenance':{}})+'\n')
    before=raw.read_bytes();out=tmp_path/'comparison.jsonl'
    receipt=normalize_patches(raw,manifest,out)
    assert raw.read_bytes()==before
    result=json.loads(out.read_text())
    assert result['position']==[3,4] and result['position_source']=='prior_only'
    assert result['provenance']['proposal_source']=='fresh_detector_observation'
    assert receipt['accepted']==1 and receipt['coordinates_changed'] is False
