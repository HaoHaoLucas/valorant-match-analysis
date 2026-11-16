import pytest
from pathlib import Path

from src.vod_enrichment import smoke_dataset as dataset, smoke_locations, smoke_registry, smoke_yolo, store


def cast(cid='c1', ability='dark-cover', player='p1', at=-1000):
    return {'id':cid,'ability_id':ability,'player_id':player,'action_ms':at,'category':'smoke','cast_pos_rib':None}


def point(pid='s1', ids=('c1',), status='inferred', ability='dark-cover'):
    return {'id':pid,'legacy_ids':[],'kind':'point','map_asset_version':'map',
            'coordinate_space':'plot_percent','alignment_version':'alignment',
            'position_basis':'smoke_body','compatible_ability_ids':[ability],
            'first_observation':'left_censored','supporting_path_ids':[],
            'quality':{'status':'candidate','method':'observed','score':.9},
            'association':{'status':status,'candidate_cast_ids':list(ids),'reason':'test source evidence'},
            'samples':[{'point':[30,40],'video_ms':100,'action_ms':0}, {'point':[30,40],'video_ms':300,'action_ms':200}],
            'evidence':[{'asset_id':'source','video_ms':100,'frame_ms':16}]}


def packet(points=None, casts=None):
    return {'map_id':'1-m1','round_num':1,'generation':'g','revision':0,
            'casts':casts or [cast()],'players':[{'player_id':'p1','team':'A','agent':'omen'}],
            'smoke_positions':points or [],'coverage':{'yolo_smoke':{'status':'available'}}}


def test_astra_actual_id_and_stars_not_smoke():
    from src.vod_enrichment.replay import SMOKES
    assert 'nebula-dissipate' in SMOKES and 'stars' not in SMOKES
    assert smoke_registry.RULES['ruse'].posthumous
    assert smoke_registry.RULES['poison-cloud'].repeatable


def test_every_cast_survives_missing_video_including_preparation():
    p=packet(casts=[cast(),cast('c2','nebula-dissipate')]);p['coverage']={}
    locations,casts=smoke_locations.derive(p)
    assert locations['status']=='not_processed'
    assert len(casts)==2 and casts[0]['action_ms']==-1000
    assert all(c['status']=='not_processed' and not c['position_ids'] for c in casts)


def test_each_cast_coverage_is_separate_from_round_processing_and_candidates():
    p = packet([point(ids=('c1','c2'), status='ambiguous')], [cast(at=1000), cast('c2', at=2200)])
    p['smoke_positions'][0]['samples'][0]['action_ms'] = 500
    p['alignment'] = [dict(kind='live', action_start_ms=0, action_end_ms=2000)]
    _, casts = smoke_locations.derive(p)
    assert casts[0]['status'] == 'ambiguous'
    assert casts[1]['status'] == 'event_video_uncovered'
    assert casts[1]['candidate_position_ids'] == ['s1']
    assert casts[1]['video_coverage']['reason'] == 'outside_aligned_video'
    p['alignment'].append(dict(kind='replay', action_start_ms=2000, action_end_ms=2500))
    assert smoke_locations.derive(p)[1][1]['video_coverage']['reason'] == 'non_live_segment'


def test_matched_delayed_deployment_keeps_match_despite_uncovered_cast():
    p = packet([point(ability='poison-cloud', status='reviewed')], [cast(ability='poison-cloud')])
    p['alignment'] = []
    _, casts = smoke_locations.derive(p)
    assert casts[0]['status'] == 'matched'
    assert casts[0]['video_coverage']['status'] == 'uncovered'


def test_omen_time_only_single_candidate_establishes_event_under_selected_policy():
    rows,_=smoke_locations.derive(packet([point(status='unknown')]))
    assert rows['rows'][0]['player_id']=='p1' and rows['rows'][0]['cast_id']=='c1'
    assert rows['rows'][0]['association_basis']=='time_unique'


def test_omen_time_unique_does_not_require_colour_path_or_precise_clock():
    p=point(status='unknown');p['cast_link_status']='unresolved'
    for s in p['samples']:s['alignment_error_ms']=1500
    rows,_=smoke_locations.derive(packet([p]))
    assert rows['rows'][0]['cast_id']=='c1'


def test_omen_unique_path_does_not_require_precise_clock_or_known_body_time():
    p=point();p['supporting_path_ids']=['observed-omen-path'];p['cast_link_status']='needs_semantic_review'
    for s in p['samples']:s.update(action_ms=None,alignment_error_ms=1500)
    rows,_=smoke_locations.derive(packet([p]))
    assert rows['rows'][0]['cast_id']=='c1' and rows['rows'][0]['association_basis']=='path'


def test_omen_visible_path_with_two_candidate_events_is_still_ambiguous():
    p=point(ids=('c1','c2'));p['supporting_path_ids']=['observed-omen-path']
    rows,_=smoke_locations.derive(packet([p],[cast(),cast('c2')]))
    assert rows['rows'][0]['cast_id'] is None


def test_omen_policy_preserves_competing_other_skill_and_manual_unknown():
    p=point(ids=('c1','c2'),status='ambiguous');p['compatible_ability_ids']=['dark-cover','cyber-cage']
    rows,_=smoke_locations.derive(packet([p],[cast(),cast('c2','cyber-cage')]))
    assert rows['rows'][0]['cast_id'] is None
    p=point(status='unknown');p['quality']['method']='manual'
    rows,_=smoke_locations.derive(packet([p]))
    assert rows['rows'][0]['cast_id'] is None


def test_omen_fragments_can_reference_same_event_without_inventing_more_casts():
    rows,casts=smoke_locations.derive(packet([point('a',status='unknown'),point('b',status='unknown')]))
    assert [r['cast_id'] for r in rows['rows']]==['c1','c1']
    assert len(casts)==1 and casts[0]['position_ids']==['a','b']


def test_omen_late_cast_is_not_used_as_origin_of_already_observed_smoke():
    p=point(status='unknown');p['samples'][-1]['action_ms']=15000
    rows,_=smoke_locations.derive(packet([p],[cast(at=10000)]))
    assert rows['rows'][0]['cast_id'] is None


def test_future_persistent_cast_is_retrieved_but_cannot_block_earlier_omen_origin():
    p=point(ids=('c1','c2'),status='ambiguous');p['compatible_ability_ids']=['dark-cover','cyber-cage']
    p['samples'][-1]['action_ms']=15000
    rows,_=smoke_locations.derive(packet([p],[cast(),cast('c2','cyber-cage',at=10000)]))
    assert rows['rows'][0]['candidate_cast_ids']==['c1','c2']
    assert rows['rows'][0]['cast_id']=='c1'


def test_same_owner_different_casts_remains_ambiguous():
    rows,casts=smoke_locations.derive(packet([point(ids=('c1','c2'))],[cast(),cast('c2')]))
    assert rows['rows'][0]['player_id']=='p1' and rows['rows'][0]['cast_id'] is None
    assert all(c['status']=='ambiguous' for c in casts)


def test_simultaneous_group_smokes_do_not_invent_event_order():
    rows,_=smoke_locations.derive(packet([point('a',('c1','c2'),ability='sky-smoke'),point('b',('c1','c2'),ability='sky-smoke')],
                                       [cast(ability='sky-smoke'),cast('c2','sky-smoke')]))
    assert all(r['cast_id'] is None for r in rows['rows'])


def test_reviewed_assignment_wins_over_competing_automatic_point():
    rows,_=smoke_locations.derive(packet([point('a',status='reviewed'),point('b')]))
    assert rows['rows'][0]['cast_id']=='c1' and rows['rows'][1]['cast_id'] is None


def test_viper_reactivation_needs_shared_observed_deployment():
    points=[point('a',ability='poison-cloud'),point('b',ability='poison-cloud')]
    p=packet(points,[cast(ability='poison-cloud')])
    rows,_=smoke_locations.derive(p)
    assert all(r['cast_id'] is None for r in rows['rows'])
    for item in points:item['supporting_path_ids']=['deployment-1']
    rows,_=smoke_locations.derive(p)
    assert all(r['cast_id']=='c1' for r in rows['rows'])


def test_stationary_episodes_do_not_bridge_gap():
    samples=[{'video_ms':t,'center_native':[20,20]} for t in (0,100,200,2000,2100,2200)]
    assert len(smoke_yolo.stationary(samples))==2


def config(mid,role,asset):
    return {'map_id':mid,'role':role,'video':{'asset_id':asset}}


def test_split_rejects_same_series_or_video(tmp_path):
    with pytest.raises(ValueError,match='series_id'):
        dataset.freeze_splits([config('1-m1','calibration','a'),config('1-m2','holdout','b')],tmp_path)
    with pytest.raises(ValueError,match='asset_id'):
        dataset.freeze_splits([config('1-m1','calibration','a'),config('2-m1','holdout','a')],tmp_path)
    assert not (tmp_path/'splits.json').exists()


def test_frozen_split_cannot_be_reassigned(tmp_path):
    dataset.freeze_splits([config('1-m1','calibration','a')],tmp_path)
    with pytest.raises(ValueError,match='reassigned'):
        dataset.freeze_splits([config('1-m1','holdout','a')],tmp_path)


def image_row():
    return {'id':'i','image_sha256':'hash','split':'train','width':100,'height':100,'prediction_exposed':True}


def review_row():
    return {'id':'i','image_sha256':'hash','fully_annotated':True,'reviewer':'reviewer',
            'reviewer_type':'assistant_visual_review','note':'inspected source pixels',
            'prediction_exposed':False,'annotations':[]}


def test_unreviewed_predictions_never_become_training_negatives(tmp_path):
    store.atomic_json(tmp_path/'manifest.json',{'images':[dict(image_row(),review_status='pending',annotations=[])]})
    with pytest.raises(ValueError,match='Insufficient reviewed'):
        dataset.prepare(tmp_path,pilot=True)
    assert not (tmp_path/'labels').exists()


def test_review_requires_complete_frame_correct_hash_and_real_identity():
    for patch in ({'fully_annotated':False},{'image_sha256':'wrong'},{'reviewer_type':'model_prediction'}):
        with pytest.raises(ValueError):dataset.validate_review(image_row(),review_row()|patch)
    assert dataset.validate_review(image_row(),review_row())['annotations']==[]


def test_holdout_rejects_prediction_exposed_reference():
    with pytest.raises(ValueError,match='source-only'):
        dataset.validate_review(image_row()|{'split':'test'},review_row())


def test_review_rejects_invalid_geometry_and_missing_instance():
    for obj in ({'class_name':'smoke_body','box':[0,0,101,30],'instance_id':'a'},
                {'class_name':'smoke_body','box':[0,0,30,30]}):
        with pytest.raises(ValueError):dataset.validate_review(image_row(),review_row()|{'annotations':[obj]})


def test_coco_model_cannot_be_used_as_smoke_model(tmp_path):
    path=tmp_path/'model.json';store.atomic_json(path,{'classes':['person']})
    with pytest.raises(ValueError,match='five-class'):smoke_yolo.model_metadata(path)


def test_artifact_stale_preserves_manual_edit_and_reports_conflict(tmp_path):
    from src.vod_enrichment import smoke_artifacts
    d=store.round_dir('1-m1',1,tmp_path);d.mkdir(parents=True)
    base={'map_id':'1-m1','round_num':1,'generation':'g','ultimate_timeline':[],
          'utility_instances':[],'alignment':[],'source':{}}
    store.atomic_json(d/'yolo-smoke.json',{'version':smoke_artifacts.VERSION,'map_id':'1-m1','round_num':1,
        'input_digest':'old','positions':[point()],'model_sha256':'model'})
    loaded=smoke_artifacts.apply(base,d)
    assert loaded['smoke_positions']==[] and loaded['coverage']['yolo_smoke']['status']=='stale'
    corrected=point(status='reviewed');corrected['quality']['method']='manual'
    change={'revision':1,'operation':'upsert','collection':'smoke_positions','record_id':'s1',
            'record':corrected,'position_input_digest':store.digest(point())}
    result=store.materialize(loaded,[change])
    assert result['smoke_positions'][0]['quality']['method']=='manual'
    assert any(c['kind']=='position_input_changed' for c in result['coverage']['review_conflicts'])
    assert store.materialize(loaded,[change,{'revision':2,'operation':'revert','revert_revision':1}])['smoke_positions']==[]


def test_bytetrack_keeps_only_observations_and_resets_on_cut():
    pytest.importorskip('ultralytics')
    def frame(t,valid=True):
        return {'video_ms':t,'action_ms':t,'alignment_error_ms':0,'segment':0,'valid':valid,'shape':[100,100],
                'hits':[{'box':[10,10,30,30],'class_id':0,'confidence':.9,'center_native':[20,20]}] if valid else []}
    tracks=smoke_yolo.trace([frame(0),frame(100),frame(200,False),frame(300),frame(400)])
    assert len(tracks)==2
    assert sum(len(t['samples']) for t in tracks)==4
    assert all(s['video_ms']!=200 for t in tracks for s in t['samples'])


def test_known_viper_owner_does_not_confirm_unverified_event_semantics():
    p=point(ability='poison-cloud');p['cast_link_status']='needs_semantic_review'
    rows,casts=smoke_locations.derive(packet([p],[cast(ability='poison-cloud')]))
    assert rows['rows'][0]['player_id']=='p1' and rows['rows'][0]['cast_id'] is None
    assert casts[0]['status']=='ambiguous'


def test_delayed_cage_search_includes_preparation_and_clove_has_no_alive_filter():
    ctx={'casts':[cast('cage','cyber-cage','p1',-90000),cast('clove','ruse','p2',50)],
         'players':[{'player_id':'p1','agent':'cypher','team':'A'},{'player_id':'p2','agent':'clove','team':'A'}],
         'life_states':[{'player_id':'p2','alive':False,'action_ms':0}]}
    samples=[{'action_ms':100},{'action_ms':300}]
    assert smoke_yolo.candidates_for(samples,'cage_body',ctx)==['cage']
    assert 'clove' in smoke_yolo.candidates_for(samples,'smoke_body',ctx)


def test_deployment_cue_never_crosses_a_broadcast_cut():
    def samples(times):
        return [{'video_ms':t,'action_ms':t,'center_native':[30,40],'segment':0,'alignment_error_ms':20,
                 'confidence':.9,'center_basis':'box_center_estimate'} for t in times]
    tracks=[{'id':'device','epoch':1,'class_name':'deployed_device','samples':samples([0,100,200])},
            {'id':'body','epoch':2,'class_name':'smoke_body','samples':samples([300,400,500])}]
    ctx={'map_id':'1-m1','round_num':1,'players':[],'casts':[]}
    cfg={'video':{'fps':60,'asset_id':'source'},'minimap':{'rect':[0,0,100,100],'homography':[[1,0,0],[0,1,0],[0,0,1]]}}
    assert not smoke_yolo.positions(tracks,ctx,cfg,[])[0]['supporting_path_ids']
    tracks[1]['epoch']=1
    assert smoke_yolo.positions(tracks,ctx,cfg,[])[0]['supporting_path_ids']==['deployment-device']


def test_layout_gate_rejects_rotation_and_hidden_map_without_relabeling():
    import cv2
    import numpy as np
    from src.vod_enrichment.smoke_layout import check
    image=np.zeros((150,150,3),np.uint8)
    for rect in [(5,9,63,42),(22,55,110,83),(92,95,142,141)]:
        cv2.rectangle(image,rect[:2],rect[2:],(230,230,230),1)
    mask=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),50,130).astype(np.float32)/255
    reference={'mask':mask,'norm':float(np.linalg.norm(mask)),'threshold':.4}
    assert check(image,reference)['coordinate_transform_valid']
    rotated=cv2.warpAffine(image,cv2.getRotationMatrix2D((75,75),27,1),(150,150))
    assert not check(rotated,reference)['coordinate_transform_valid']
    assert not check(np.zeros_like(image),reference)['coordinate_transform_valid']


def test_reviewed_negatives_alone_cannot_start_pilot_training(tmp_path):
    rows=[dict(image_row(),id=s,split=s,review_status='reviewed',annotations=[]) for s in ('train','val')]
    store.atomic_json(tmp_path/'manifest.json',{'images':rows})
    with pytest.raises(ValueError,match='Insufficient reviewed'):dataset.prepare(tmp_path,pilot=True)


def training_fixture(root):
    import cv2
    import numpy as np
    rows=[];splits={}
    for n,split in enumerate(('train','val','test','train')):
        mid=f'{n+1}-m1';iid=f'{mid}-r1-100'
        path=root/'images'/f'{iid}.png';path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path),np.full((100,100,3),n*50,np.uint8))
        row=image_row()|{'id':iid,'image':f'images/{iid}.png','image_sha256':dataset.sha256(path),
            'map_id':mid,'round_num':1,'series_id':str(n+1),'asset_id':f'asset{n}',
            'split':split,'review_status':'pending','annotations':[],'prediction_exposed':split!='test'}
        if n<3:
            row=dataset.validate_review(row,review_row()|{'id':iid,'image_sha256':row['image_sha256'],
                'annotations':[{'class_name':'smoke_body','box':[10,20,30,40],'instance_id':'one'}]})
        rows.append(row);splits[mid]={k:row[k] for k in ('series_id','asset_id','split')}
    store.atomic_json(root/'manifest.json',{'registry':smoke_registry.manifest(),'images':rows})
    store.atomic_json(root/'splits.json',{'maps':splits})
    return rows


def test_training_bundle_freezes_reviewed_pixels_and_labels_without_test_leak(tmp_path):
    rows=training_fixture(tmp_path)
    first=dataset.prepare(tmp_path,pilot=True)
    metadata=dataset.read(first.parent/'training-input.json')
    frozen=dataset.read(Path(metadata['manifest_file']))
    assert store.digest(frozen)==metadata['manifest_sha256']
    assert {r['id'] for r in frozen['images']}=={r['id'] for r in rows[:2]}
    assert all(s['split']!='test' for s in frozen['splits'].values())
    assert {p.stem for p in (first.parent/'images').glob('*.png')}=={r['id'] for r in rows[:2]}
    label=first.parent/'labels'/f"{rows[0]['id']}.txt"
    original=label.read_text()
    rows[0]['annotations'][0]['box']=[40,50,70,80]
    store.atomic_json(tmp_path/'manifest.json',{'registry':smoke_registry.manifest(),'images':rows})
    second=dataset.prepare(tmp_path,pilot=True)
    assert first!=second and label.read_text()==original
    assert (second.parent/'labels'/label.name).read_text()!=original
    # Source editing cannot mutate the already frozen pixels via a hard link.
    (tmp_path/rows[0]['image']).write_bytes(b'changed source')
    assert dataset.sha256(first.parent/'images'/f"{rows[0]['id']}.png")==rows[0]['image_sha256']
    with pytest.raises(ValueError,match='Image changed'):dataset.prepare(tmp_path,pilot=True)


def test_modified_frozen_training_label_is_rejected(tmp_path):
    rows=training_fixture(tmp_path)
    path=dataset.prepare(tmp_path,pilot=True)
    (path.parent/'labels'/f"{rows[0]['id']}.txt").write_text('0 0.1 0.1 0.1 0.1')
    with pytest.raises(ValueError,match='Frozen training label changed'):dataset.prepare(tmp_path,pilot=True)


def test_different_recovered_clips_from_same_video_cannot_cross_splits(tmp_path):
    configs=[{'map_id':f'{i}-m1','role':role,'video':{'asset_id':f'clip{i}','video_id':'same-broadcast'}}
             for i,role in [(1,'calibration'),(2,'holdout')]]
    dataset.freeze_splits(configs[:1],tmp_path)
    with pytest.raises(ValueError,match='Original source video crosses'):
        dataset.freeze_splits(configs[1:],tmp_path)
