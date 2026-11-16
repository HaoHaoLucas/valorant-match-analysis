import json
import pytest
from src.vod_enrichment import smoke_yolo, store
from src.vod_enrichment.schema import SmokePositionCandidate


@pytest.mark.parametrize('classes', [['smoke_body'],list(reversed(smoke_yolo.CLASSES))])
def test_model_class_declaration_not_fixed_order(tmp_path,classes):
    weights=tmp_path/'weights.pt';weights.write_bytes(b'fixture')
    path=tmp_path/'model.json';store.atomic_json(path,{'classes':classes,'weights':str(weights),'model_sha256':smoke_yolo.sha256(weights)})
    assert smoke_yolo.model_metadata(path)['classes']==classes
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):smoke_yolo.model_metadata(path)


def test_native_pixels_are_not_plot_percent():
    value=dict(id='s',kind='point',map_asset_version='map',alignment_version='a',
               samples=[dict(video_ms=0,point=[50,50])],evidence=[dict(asset_id='source',video_ms=0,frame_ms=16)],
               quality=dict(status='candidate',method='observed'),association=dict(status='unknown',reason='test'),center_native=[400,320])
    assert SmokePositionCandidate.model_validate(value).center_native==(400,320)


def test_icon_colour_cannot_establish_team_or_event():
    samples=[dict(video_ms=t,action_ms=t,alignment_error_ms=1500,segment=0,center_native=[30,40],confidence=.9,
                  center_basis='box_center_estimate',colour='teal') for t in (0,100,200)]
    ctx={'map_id':'1-m1','round_num':1,'players':[{'player_id':'p','team':'A','agent':'omen'}],
         'casts':[{'id':'c','player_id':'p','ability_id':'dark-cover','action_ms':0}]}
    cfg={'video':{'fps':60,'asset_id':'source'},'minimap':{'rect':[0,0,100,100],'homography':[[1,0,0],[0,1,0],[0,0,1]]}}
    tracks=[{'id':'t','class_name':'smoke_body','epoch':1,'samples':samples}]
    p=smoke_yolo.positions(tracks,ctx,cfg,[],{'A':'teal'})[0]
    assert p['association']['status']=='unknown' and p['cast_link_status']=='unresolved'
    for s in samples:s['team_colour_verified']=True
    p=smoke_yolo.positions(tracks,ctx,cfg,[],{'A':'teal'})[0]
    assert p['association']['status']=='inferred' and p['cast_link_status']=='needs_semantic_review'


def test_reordered_tracking_preserves_declared_semantics():
    pytest.importorskip('ultralytics')
    samples=[dict(video_ms=t,action_ms=t,alignment_error_ms=0,segment=0,valid=True,shape=[100,100],
                  hits=[dict(box=[10,10,30,30],class_id=0,confidence=.9,center_native=[20,20])]) for t in (0,100,200)]
    assert smoke_yolo.trace(samples,('cage_body','smoke_body'))[0]['class_name']=='cage_body'


def test_overlapping_tracks_do_not_collide_on_rounded_position_id():
    samples=[dict(video_ms=t,action_ms=t,alignment_error_ms=1500,segment=0,
                  center_native=[30,40],confidence=.9,center_basis='box_center_estimate') for t in (0,100,200)]
    ctx={'map_id':'1-m1','round_num':1,'players':[],'casts':[]}
    cfg={'video':{'fps':60,'asset_id':'source'},'minimap':{'rect':[0,0,100,100],
         'homography':[[1,0,0],[0,1,0],[0,0,1]]}}
    tracks=[{'id':str(i),'class_name':'smoke_body','samples':samples} for i in range(3)]
    rows=smoke_yolo.positions(tracks,ctx,cfg,[])
    assert len(rows)==len({r['id'] for r in rows})==3
    assert rows==smoke_yolo.positions(tracks,ctx,cfg,[])
    assert rows[0]['id']==smoke_yolo.positions(tracks[:1],ctx,cfg,[])[0]['id']


def test_trial_reference_rejects_incomplete_and_prediction_exposed(tmp_path):
    from src.vod_enrichment.smoke_trial import import_reference
    frozen={'windows':[{'id':str(i)} for i in range(24)]};store.atomic_json(tmp_path/'windows.json',frozen)
    path=tmp_path/'input.json';store.atomic_json(path,dict(windows_digest=store.digest(frozen),prediction_exposed=True,windows=[]))
    with pytest.raises(ValueError,match='precede'):import_reference(path,tmp_path)
    store.atomic_json(path,dict(windows_digest=store.digest(frozen),prediction_exposed=False,windows=[]))
    with pytest.raises(ValueError,match='24'):import_reference(path,tmp_path)


def test_instance_metrics_penalize_duplicates_and_unknown_reference_is_not_correct():
    from src.vod_enrichment.smoke_trial import score_instances
    refs=[dict(center_native=[10,10],video_window_ms=[0,1000],player_id='p',cast_id='c'),
          dict(center_native=[60,60],video_window_ms=[0,1000],player_id=None,cast_id=None)]
    pred=[dict(center_native=[10,10],source_video_window_ms=[0,1000],player_id='p',cast_id='c'),
          dict(center_native=[11,10],source_video_window_ms=[0,1000],player_id='p',cast_id='c'),
          dict(center_native=[60,60],source_video_window_ms=[0,1000],player_id='unknown-owner',cast_id='unknown-cast')]
    r=score_instances(refs,pred)
    assert r['spatial_matches_within_5px']==2 and r['false_or_fragmented_instances']==1
    assert r['cast_id']['automatic_assignments']==2 and r['cast_id']['correct']==1
    assert r['cast_id']['unreadable_references']==1 and r['cast_id']['assigned_readable_references']==1


def test_trial_cannot_evaluate_before_source_reference_freeze(tmp_path):
    from src.vod_enrichment.smoke_trial import evaluate
    with pytest.raises(ValueError,match='frozen'):evaluate(destination=tmp_path)


def test_native_center_projects_with_full_frame_crop_offset():
    samples=[dict(video_ms=t,action_ms=t,alignment_error_ms=1500,segment=0,
                  center_native=[400,320],confidence=.9,center_basis='box_center_estimate') for t in (0,100,200)]
    ctx={'map_id':'1-m1','round_num':1,'players':[],'casts':[]}
    cfg={'video':{'fps':60,'asset_id':'source'},'minimap':{'rect':[40,40,415,415],
         'homography':[[.1,0,-4],[0,.2,-8],[0,0,1]]}}
    row=smoke_yolo.positions([{'id':'t','class_name':'smoke_body','samples':samples}],ctx,cfg,[])[0]
    assert row['center_native']==[400,320]
    assert row['samples'][0]['point']==pytest.approx([36,56])
    assert row['evidence'][0]['crop']==[40,40,415,415]


def test_trial_reference_rejects_changed_source_before_reading_predictions(tmp_path):
    from src.vod_enrichment.smoke_trial import evaluate
    config=tmp_path/'configs/1-m1.json';store.atomic_json(config,{'version':'new'})
    windows={'windows':[{'map_id':'1-m1','round_num':1,'config_sha256':'old'}]}
    store.atomic_json(tmp_path/'windows.json',windows)
    reference={'windows_digest':store.digest(windows),'windows':[]}
    store.atomic_json(tmp_path/'reference-freeze.json',{'reference':reference,'reference_sha256':store.digest(reference)})
    with pytest.raises(ValueError,match='config changed'):evaluate(root=tmp_path,destination=tmp_path)


def test_operational_report_does_not_open_sealed_predictions_or_count_stale_models(tmp_path,monkeypatch):
    from src.vod_enrichment import smoke_trial, replay
    store.atomic_json(tmp_path/'windows.json',{'rounds':[{'map_id':'270-m1','round_num':i} for i in (1,2)]})
    store.atomic_json(tmp_path/'run.json',{'model_sha256':'current','rounds':{
        '270-m1-r1':{'status':'processed','prediction_visibility':'sealed','reference_window':True},
        '270-m1-r2':{'status':'processed','prediction_visibility':'published_candidate','positions':5}}})
    store.atomic_json(tmp_path/'processed/270-m1-r2.json',{'model_sha256':'old'})
    monkeypatch.setattr(store,'load',lambda *args:({'alignment':[]},None))
    original=smoke_trial.read
    def guarded(path):
        assert 'sealed' not in path.parts
        return original(path)
    monkeypatch.setattr(smoke_trial,'read',guarded)
    result=smoke_trial.report(root=tmp_path,destination=tmp_path)
    assert result['sealed_predictions_read'] is False and result['accuracy_metrics'] is None
    assert result['maps'][0]['statuses']=={'processed':1,'stale':1}
    assert result['maps'][0]['published_candidate_positions']==0
