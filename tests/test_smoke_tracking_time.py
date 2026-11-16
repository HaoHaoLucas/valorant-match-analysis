import copy

import pytest

from src.vod_enrichment import smoke_yolo


def frame(t, targets=(20,), valid=True, segment=0):
    return {'video_ms':t,'action_ms':t,'alignment_error_ms':0,'segment':segment,
            'valid':valid,'shape':[100,100],
            'hits':[{'box':[x-8,12,x+8,28],'class_id':0,'confidence':.9,
                     'center_native':[x,20]} for x in targets] if valid else []}


@pytest.mark.parametrize('step',[10,20,100])
def test_short_occlusion_preserves_identity_at_every_sampling_rate(step):
    pytest.importorskip('ultralytics')
    samples=[frame(t,() if 100<t<500 else (20,)) for t in range(0,701,step)]
    original=copy.deepcopy(samples)
    tracks=smoke_yolo.trace(samples,['smoke_body'])
    assert len(tracks)==1
    assert [s['video_ms'] for s in tracks[0]['samples']]==[f['video_ms'] for f in samples if f['hits']]
    assert samples==original


def test_missing_target_expires_by_own_last_detection_even_with_other_targets():
    pytest.importorskip('ultralytics')
    samples=[frame(t,(20,70) if t<=100 or t>=700 else (70,)) for t in range(0,901,20)]
    tracks=smoke_yolo.trace(samples,['smoke_body'])
    left=[t for t in tracks if t['samples'][0]['center_native'][0]==20]
    right=[t for t in tracks if t['samples'][0]['center_native'][0]==70]
    assert len(left)==2 and len(right)==1
    assert all(not (t['samples'][0]['video_ms']<200 and t['samples'][-1]['video_ms']>600) for t in left)


def test_exact_500ms_gap_is_allowed_and_more_than_500ms_is_not():
    pytest.importorskip('ultralytics')
    for reappear,expected in [(600,1),(610,2)]:
        samples=[frame(t,(20,) if t<=100 or t>=reappear else ()) for t in range(0,801,10)]
        tracks=smoke_yolo.trace(samples,['smoke_body'])
        assert len(tracks)==expected


def test_mixed_refinement_keeps_short_gap_but_never_crosses_invalid_frame():
    pytest.importorskip('ultralytics')
    samples=[frame(0),frame(100),*[frame(t,()) for t in range(120,400,10)],frame(400),frame(500)]
    assert len(smoke_yolo.trace(samples,['smoke_body']))==1
    samples.insert(-2,frame(390,valid=False))
    assert len(smoke_yolo.trace(samples,['smoke_body']))==2


def test_visible_outline_survives_unrelated_background_edges():
    import cv2
    import numpy as np
    from src.vod_enrichment.smoke_layout import check
    image=np.zeros((160,160,3),np.uint8)
    for a,b in [((8,8),(65,65)),((93,9),(148,61)),((11,95),(68,148)),((97,97),(147,143))]:
        cv2.rectangle(image,a,b,(230,230,230),1)
    mask=(cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),50,130)>0).astype(np.float32)
    clean=image.copy()
    background=np.random.default_rng(42).integers(0,256,image.shape,dtype=np.uint8)
    safe=cv2.dilate((mask>0).astype(np.uint8),np.ones((9,9),np.uint8))==0
    image[safe]=background[safe]
    ref={'mask':mask,'norm':float(np.linalg.norm(mask)),'threshold':.8}
    result=check(image,ref)
    assert result['coordinate_transform_valid'] and result['reason']=='calibrated_outline_supported'
    assert not check(np.zeros_like(image),ref)['coordinate_transform_valid']
    assert not check(np.full_like(image,255),ref)['coordinate_transform_valid']
    moved=cv2.warpAffine(clean,np.float32([[1,0,9],[0,1,0]]),(160,160))
    assert not check(moved,ref)['coordinate_transform_valid']
    partial=clean.copy();partial[:80]=0
    assert not check(partial,ref)['coordinate_transform_valid']


def test_random_background_cannot_replace_calibrated_outline():
    import cv2
    import numpy as np
    from src.vod_enrichment.smoke_layout import check
    mask=np.zeros((160,160),np.float32)
    for a,b in [((8,8),(65,65)),((93,9),(148,61)),((11,95),(68,148)),((97,97),(147,143))]:
        cv2.rectangle(mask,a,b,1,1)
    image=np.random.default_rng(42).integers(0,256,(160,160,3),dtype=np.uint8)
    ref={'mask':mask,'norm':float(np.linalg.norm(mask)),'threshold':.8}
    assert not check(image,ref)['coordinate_transform_valid']


def test_current_connected_omen_path_retains_its_occluded_origin_association():
    def samples(times,points):
        return [dict(video_ms=t,action_ms=t,alignment_error_ms=1500,segment=0,
                     center_native=p,confidence=.9,center_basis='box_center_estimate')
                for t,p in zip(times,points)]
    cast={'id':'cast','ability_id':'dark-cover','player_id':'p','action_ms':0,
          'cast_pos_rib':{'x':0,'y':0}}
    ctx={'map_id':'m','round_num':1,'casts':[cast],
         'players':[{'player_id':'p','agent':'omen','team':'A'}]}
    cfg={'video':{'fps':60,'asset_id':'video'},'minimap':{'rect':[0,0,100,100],
         'homography':[[1,0,0],[0,1,0],[0,0,1]]}}
    marker={'id':'path','epoch':1,'class_name':'moving_marker',
        'source_association':{'status':'inferred','candidate_cast_ids':['cast']},
        'samples':samples([100,200,300],[[10,40],[20,40],[30,40]])}
    body={'id':'body','epoch':1,'class_name':'smoke_body',
          'samples':samples([400,500,600],[[30,40]]*3)}
    row=smoke_yolo.positions([marker,body],ctx,cfg,[])[0]
    assert row['supporting_path_ids']==['path']
    assert row['association']['status']=='inferred'
    from src.vod_enrichment.smoke_locations import omen_rule_link
    assert omen_rule_link(row,['cast'],{'cast':cast})==('cast','path')
    # A refreshed path never crosses a cut just because its source cast is known.
    body['epoch']=2
    assert not smoke_yolo.positions([marker,body],ctx,cfg,[])[0]['supporting_path_ids']


def test_reused_path_coordinates_are_serializable_and_stale_paths_are_not_used(monkeypatch):
    import json
    import numpy as np
    from src.vod_enrichment import omen_flight,attribution_features
    samples=[{'video_ms':t,'action_ms':t,'alignment_error_ms':1500,'point':[20,30]}
             for t in (0,100,200)]
    overlay={'status':'processed','records':[{'id':'path','samples':samples,
        'association':{'status':'inferred','candidate_cast_ids':['cast']}}]}
    monkeypatch.setattr(omen_flight,'read_overlay',lambda *args:overlay)
    monkeypatch.setattr(attribution_features,'inverse_points',lambda *args:np.array([[20,30]]*3,dtype=np.float32))
    frames=[frame(t) for t in (0,100,200)]
    tracks,status=smoke_yolo.existing_markers('m',1,{'minimap':{}},{},frames,None)
    assert status=='processed' and len(tracks)==1
    assert json.loads(json.dumps(tracks))[0]['samples'][0]['center_native']==[20,30]
    assert tracks[0]['source_association']['candidate_cast_ids']==['cast']
    overlay['status']='stale'
    assert smoke_yolo.existing_markers('m',1,{}, {},frames,None)==([], 'stale')


def test_public_trial_refreshes_paths_before_yolo_but_keeps_reference_sealed(tmp_path,monkeypatch):
    ultralytics=pytest.importorskip('ultralytics')
    from src.vod_enrichment import smoke_trial,omen_flight,smoke_instances,store
    calls=[]
    monkeypatch.setattr(ultralytics,'YOLO',lambda *args:None)
    monkeypatch.setattr(smoke_yolo,'model_metadata',lambda *args:{'weights':'unused','model_sha256':'hash'})
    monkeypatch.setattr(smoke_trial,'freeze',lambda *args:{'rounds':[{'map_id':'m','round_num':1},{'map_id':'m','round_num':2}],
        'windows':[{'map_id':'m','round_num':2}]})
    monkeypatch.setattr(omen_flight,'process_round',lambda mid,n,root:calls.append(('paths',n)))
    monkeypatch.setattr(smoke_instances,'process',lambda key,root:calls.append(('group',key)))
    def process(mid,n,model_path,root,**kwargs):
        calls.append(('yolo',n,kwargs['publish']))
        store.atomic_json(kwargs['output'],{'processing_coverage':{'status':'processed'},'positions':[],'tracks':[]})
    monkeypatch.setattr(smoke_yolo,'process',process)
    smoke_trial.run(tmp_path/'model.json',tmp_path,tmp_path/'trial')
    assert calls==[('paths',1),('yolo',1,True),('group','m-r1'),('yolo',2,False)]
