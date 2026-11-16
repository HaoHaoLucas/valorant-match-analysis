import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.vod_enrichment.alignment import Segment,map_time,segments_from,refinement_windows
from src.vod_enrichment.schema import Correction,Geometry,Quality,RoundData,Utility,Ultimate
from src.vod_enrichment import store,replay

EV={'asset_id':'video1','video_ms':1000,'frame_ms':1000/60}
QUALITY={'status':'candidate','method':'observed','score':.8}


def observation(**kwargs):
    return {'id':'u1','player_id':'1','start_ms':-1000,'end_ms':2000,'points':7,'required':7,
            'ready':True,'active':None,'evidence':[EV],'quality':QUALITY,**kwargs}


def round_data(**kwargs):
    return {'map_id':'270-m1','round_num':1,'generation':'v1','ultimate_timeline':[observation()],
            'utility_instances':[],**kwargs}


def test_pause_replay_and_raw_negative_time():
    segments=segments_from([
        dict(video_start_ms=0,video_end_ms=3000,action_start_ms=-1000,action_end_ms=2000,error_ms=30),
        dict(video_start_ms=3000,video_end_ms=8000,action_start_ms=2000,action_end_ms=2000,error_ms=30,kind='pause'),
        dict(video_start_ms=8000,video_end_ms=9000,action_start_ms=2000,action_end_ms=3000,error_ms=30),
        dict(video_start_ms=9000,video_end_ms=10000,action_start_ms=0,action_end_ms=1000,error_ms=30,kind='replay'),
    ])
    assert map_time(segments,0)==(-1000,30)
    assert map_time(segments,3000) is None
    assert map_time(segments,8000)==(2000,30)
    assert map_time(segments,9500) is None
    assert map_time(segments,11000) is None
    with pytest.raises(ValueError,match='Duplicate'):
        segments_from([dict(video_start_ms=0,video_end_ms=3000,action_start_ms=0,action_end_ms=3000,error_ms=0),
                       dict(video_start_ms=3000,video_end_ms=5000,action_start_ms=0,action_end_ms=2000,error_ms=0)])
    assert refinement_windows([10,20,95],0,100,10)==[(0,30),(85,100)]


@pytest.mark.parametrize('kwargs',[{'points':8},{'points':1.5},{'ready':False},{'end_ms':-1000}])
def test_ultimate_rejects_incoherent_state(kwargs):
    with pytest.raises(ValidationError):Ultimate.model_validate(observation(**kwargs))


def test_unknown_and_reset_are_distinct():
    data=round_data(ultimate_timeline=[observation(end_ms=0),observation(id='u2',start_ms=0,points=None,ready=None),
        observation(id='u3',start_ms=2000,end_ms=2100,points=0,ready=False)])
    parsed=RoundData.model_validate(data)
    assert parsed.ultimate_timeline[1].points is None
    assert parsed.ultimate_timeline[2].points==0
    data['ultimate_timeline'][2]['start_ms']=1999
    with pytest.raises(ValidationError,match='overlap'):RoundData.model_validate(data)


def test_confirmation_requires_measured_bounds_and_observation():
    for value in [dict(status='confirmed',method='inferred',time_error_ms=1),
                  dict(status='confirmed',method='manual'),dict(status='confirmed',time_error_ms=101)]:
        with pytest.raises(ValidationError):Quality.model_validate(value)
    assert Quality(status='confirmed',method='manual',time_error_ms=100).status=='confirmed'


def test_wall_toggles_motion_and_occlusion():
    def frame(t,end,x):return {'action_ms':t,'valid_until_ms':end,'geometry':{'kind':'polyline','points':[[x,20],[50,60]]},'evidence':EV,'quality':QUALITY}
    utility=Utility(id='w1',category='wall',evidence=[EV],quality=QUALITY,
        active_intervals=[{'start_ms':0,'end_ms':1000},{'start_ms':2000,'end_ms':4000}],
        geometry_frames=[frame(0,500,10),frame(500,1000,11),frame(2500,4000,15)])
    assert len(utility.active_intervals)==2
    bad=utility.model_dump();bad['geometry_frames'][1]['action_ms']=400
    with pytest.raises(ValidationError,match='overlap'):Utility.model_validate(bad)
    # Canonical plot percentages are directly stored. No second coordinate transform.
    assert utility.geometry_frames[0].geometry.points[0]==(10,20)
    with pytest.raises(ValidationError):Geometry(kind='polyline',points=[[-1,0],[20,30]])


def test_corrections_survive_rerun_and_undo_of_undo(tmp_path):
    store.write_automatic(round_data(),tmp_path)
    manual=observation(points=6,ready=False,quality={**QUALITY,'method':'manual'})
    request=Correction(expected_revision=0,generation='v1',operation='upsert',collection='ultimate_timeline',record_id='u1',record=manual,note='Observed ring')
    data,history=store.append_correction('270-m1',1,request,tmp_path)
    assert data['ultimate_timeline'][0]['points']==6
    with pytest.raises(store.ConflictError):store.append_correction('270-m1',1,request,tmp_path)
    store.write_automatic(round_data(generation='v2'),tmp_path)
    assert store.load('270-m1',1,tmp_path)[0]['ultimate_timeline'][0]['points']==6
    undo=Correction(expected_revision=1,generation='v2',operation='revert',revert_revision=1,note='Undo')
    assert store.append_correction('270-m1',1,undo,tmp_path)[0]['ultimate_timeline'][0]['points']==7
    redo=Correction(expected_revision=2,generation='v2',operation='revert',revert_revision=2,note='Restore')
    assert store.append_correction('270-m1',1,redo,tmp_path)[0]['ultimate_timeline'][0]['points']==6
    assert len(store.load('270-m1',1,tmp_path)[1])==3


def test_failed_reprocessing_does_not_replace_valid_publication(tmp_path):
    store.write_automatic(round_data(),tmp_path)
    bad=round_data(generation='bad');bad['ultimate_timeline'][0]['points']=99
    with pytest.raises(ValidationError):store.write_automatic(bad,tmp_path)
    assert store.load('270-m1',1,tmp_path)[0]['generation']=='v1'


def test_manual_interval_survives_changed_automatic_ids_and_boundaries(tmp_path):
    store.write_automatic(round_data(),tmp_path)
    manual=observation(id='reviewed',start_ms=0,end_ms=500,points=6,ready=False,
                       quality={**QUALITY,'method':'manual'})
    change=Correction(expected_revision=0,generation='v1',operation='upsert',collection='ultimate_timeline',
                      record_id='reviewed',record=manual,note='Reviewed transition boundary')
    store.append_correction('270-m1',1,change,tmp_path)
    updated=round_data(generation='v2',ultimate_timeline=[observation(id='new-id',start_ms=-500,end_ms=1000)])
    store.write_automatic(updated,tmp_path)
    rows=sorted(store.load('270-m1',1,tmp_path)[0]['ultimate_timeline'],key=lambda r:r['start_ms'])
    assert [(r['start_ms'],r['end_ms'],r['points']) for r in rows]==[(-500,0,7),(0,500,6),(500,1000,7)]
    assert len({r['id'] for r in rows})==3 and rows[1]['id']=='reviewed'
    # Automatic evidence is retained; clipping does not turn it into manual truth.
    assert rows[0]['quality']['method']=='observed' and rows[0]['evidence']==rows[2]['evidence']
    deletion=Correction(expected_revision=1,generation='v2',operation='delete',collection='ultimate_timeline',
                        record_id=rows[0]['id'],note='Exclude clipped automatic fragment')
    clipped,_=store.append_correction('270-m1',1,deletion,tmp_path)
    assert len(clipped['ultimate_timeline'])==2
    undo_delete=Correction(expected_revision=2,generation='v2',operation='revert',revert_revision=2,note='Restore fragment')
    assert len(store.append_correction('270-m1',1,undo_delete,tmp_path)[0]['ultimate_timeline'])==3
    undo=Correction(expected_revision=3,generation='v2',operation='revert',revert_revision=1,note='Undo review')
    restored,_=store.append_correction('270-m1',1,undo,tmp_path)
    assert [(r['id'],r['start_ms'],r['end_ms']) for r in restored['ultimate_timeline']]==[('new-id',-500,1000)]


def test_absence_corruption_and_asset_containment(tmp_path):
    assert store.load('270-m1',1,tmp_path)==(None,[])
    directory=store.round_dir('270-m1',1,tmp_path);directory.mkdir(parents=True)
    (directory/'automatic.json').write_text('{corrupt')
    with pytest.raises(ValueError):store.load('270-m1',1,tmp_path)
    store.atomic_json(tmp_path/'assets.json',{'bad':{'rel_path':'../secret.mp4'}})
    with pytest.raises(ValueError):store.asset_path('bad',tmp_path)
    with pytest.raises(ValueError):store.round_dir('../270-m1',1,tmp_path)
    with pytest.raises(ValueError):store.asset_path('../secret',tmp_path)


def test_death_revive_and_position_expiry_use_raw_round_clock(monkeypatch):
    raw={'map':'split','bounds':{'min':{'x':0,'y':0},'max':{'x':100,'y':100}},
         'roster':{'1':{'name':'P','team':'A'}},'agents':{'1':'omen'},'rounds':[{
             'roundNum':1,'freezetimeEndT':100000,'durationMs':108000,'attackerTeam':'A',
             'playerStates':{'1':[{'t':104000,'alive':True}]},'events':[
                 {'type':'snapshot','t':100000,'actorId':'1','pos':{'x':10,'y':20}},
                 {'type':'kill','t':101000,'targetId':'1'},
                 {'type':'snapshot','t':102000,'actorId':'1','pos':{'x':11,'y':20}},
                 {'type':'snapshot','t':104000,'actorId':'1','pos':{'x':12,'y':20}},
                 {'type':'ability','t':105000,'actorId':'1','ability':'dark-cover','pos':{'x':99,'y':99}}]}]}
    monkeypatch.setattr(replay,'load_replay',lambda *_:({'teams':['A team','B team']},raw))
    result=replay.context('270-m1',1)
    assert [(r['action_ms'],r['valid_until_ms']) for r in result['positions']]==[(0,1000),(4000,6000)]
    assert result['casts'][0]['action_ms']==5000
    assert 'pos' not in result['casts'][0]


def test_apis_keep_old_rounds_and_partial_failure_separate(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import enrichment
    app=FastAPI();app.include_router(enrichment.router)
    ctx={'map_id':'270-m1','round_num':1,'players':[{'player_id':'1'}]}
    monkeypatch.setattr(enrichment,'context',lambda *_:ctx)
    monkeypatch.setattr(store,'load',lambda *_:(None,[]))
    client=TestClient(app)
    assert client.get('/api/maps/270-m1/rounds/1/enrichment').json()['status']=='absent'
    monkeypatch.setattr(store,'load',lambda *_:(_ for _ in ()).throw(ValueError('corrupt')))
    assert client.get('/api/maps/270-m1/rounds/1/enrichment').status_code==422
    change={'expected_revision':0,'generation':'v1','operation':'delete','collection':'ultimate_timeline','record_id':'u1','note':'exclude'}
    assert client.post('/api/maps/270-m1/rounds/1/enrichment/corrections',json=change,headers={'Origin':'https://other.example'}).status_code==403


def test_model_startup_failure_does_not_disable_enrichment(monkeypatch):
    from fastapi.testclient import TestClient
    from src.api import main,enrichment
    monkeypatch.setattr(main,'bootstrap',lambda:(_ for _ in ()).throw(ModuleNotFoundError('model unavailable')))
    monkeypatch.setattr(main,'start_watcher',lambda:None)
    monkeypatch.setattr(enrichment,'context',lambda *_:{'players':[]})
    monkeypatch.setattr(store,'load',lambda *_:(None,[]))
    with TestClient(main.app) as client:
        assert client.get('/api/models').status_code==503
        assert client.get('/api/maps/270-m1/rounds/1/curve').status_code==503
        assert client.get('/api/maps/270-m1/rounds/1/enrichment').json()['status']=='absent'


def test_missing_reference_labels_never_report_an_accuracy_pass():
    from src.vod_enrichment.quality import score_reference,shape_error
    result=score_reference([{'status':'pending','kind':'ultimate'}],{})
    assert result['ultimate']['integer_accuracy'] is None
    assert result['pending']==1 and result['acceptance']=='not_evaluated'
    assert shape_error({'kind':'polyline','points':[[0,0],[1,0]]},{'kind':'polyline','points':[[0,1],[1,1]]})==1


def test_cast_association_rejects_wrong_round_and_identity_before_write(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import enrichment
    cast={'id':'270-m1-r1-e7','action_ms':-2000,'player_id':'1','ability_id':'dark-cover','category':'smoke'}
    ctx={'players':[{'player_id':'1'},{'player_id':'2'}],'casts':[cast]}
    monkeypatch.setattr(enrichment,'context',lambda *_:ctx)
    writes=[]
    monkeypatch.setattr(store,'append_correction',lambda *args:writes.append(args))
    monkeypatch.setattr(store,'asset_path',lambda *_:Path('unused'))
    monkeypatch.setattr(store,'load',lambda *_:(None,[]))
    app=FastAPI();app.include_router(enrichment.router);client=TestClient(app)
    record={'id':'smoke1','category':'smoke','player_id':'1','ability_id':'dark-cover','cast_id':cast['id'],
            'active_intervals':[{'start_ms':-1000,'end_ms':5000}],'evidence':[EV],
            'quality':{**QUALITY,'method':'manual'}}
    change={'expected_revision':0,'generation':'v1','operation':'upsert','collection':'utility_instances',
            'record_id':'smoke1','record':record,'note':'Associate observed smoke with RIB cast'}
    url='/api/maps/270-m1/rounds/1/enrichment/corrections'
    for patch in ({'cast_id':'270-m1-r2-e7'},{'player_id':'2'},{'ability_id':'sky-smoke'},{'category':'wall'}):
        assert client.post(url,json={**change,'record':{**record,**patch}}).status_code==422
    assert not writes
    assert client.post(url,json=change).status_code==200
    saved=writes[0][2].record
    assert saved['active_intervals'][0]['start_ms']==-1000
    assert cast['action_ms']==-2000


def test_ability_agent_validation_without_exact_cast_and_foreign_candidates():
    from src.api.enrichment import _validate_cast
    ctx={'players':[{'player_id':'1','agent':'omen'},{'player_id':'2','agent':'viper'}],
         'ability_agents':{'dark-cover':['omen'],'toxic-screen':['viper']},
         'casts':[{'id':'c1','player_id':'1','ability_id':'dark-cover','category':'smoke'}]}
    _validate_cast({'player_id':'1','ability_id':'dark-cover','cast_id':None},ctx)
    with pytest.raises(ValueError,match='agent'):
        _validate_cast({'player_id':'2','ability_id':'dark-cover','cast_id':None},ctx)
    with pytest.raises(ValueError,match='candidate'):
        _validate_cast({'attribution':{'candidates':[{'cast_id':'another-round','player_id':'1','ability_id':'dark-cover'}]}},ctx)


def test_atomic_replace_retries_transient_windows_reader(tmp_path,monkeypatch):
    path=tmp_path/'result.json';path.write_text('{"old":true}')
    original=store.os.replace;calls=[]
    def temporarily_busy(source,target):
        calls.append(1)
        if len(calls)<3:
            assert json.loads(path.read_text())=={'old':True}
            raise PermissionError('simulated scanner handle')
        return original(source,target)
    monkeypatch.setattr(store.os,'replace',temporarily_busy)
    monkeypatch.setattr(store.time,'sleep',lambda *_:None)
    store.atomic_json(path,{'new':True})
    assert len(calls)==3 and json.loads(path.read_text())=={'new':True}


def test_spatial_cast_association_and_agent_must_match_source_roster():
    from src.api.enrichment import _validate_cast
    ctx={'players':[{'player_id':'1','agent':'sova'},{'player_id':'2','agent':'sova'}],
         'ability_agents':{'owl-drone':['sova']},'ability_casts':[
             {'id':'c1','player_id':'1','ability_id':'owl-drone'},
             {'id':'c2','player_id':'2','ability_id':'owl-drone'}]}
    record={'cast_id':'c1','player_id':'1','ability_id':'owl-drone','agent':'sova'}
    _validate_cast({**record,'visual_spatial':[{'association':{'status':'inferred','candidate_cast_ids':['c1']}}]},ctx)
    for candidates in (['foreign'],['c2'],['c1','c2'],[]):
        with pytest.raises(ValueError):
            _validate_cast({**record,'visual_spatial':[{'association':{'status':'inferred','candidate_cast_ids':candidates}}]},ctx)
    with pytest.raises(ValueError,match='agent'):
        _validate_cast({**record,'agent':'omen'},ctx)
    _validate_cast({**record,'visual_spatial':[{'association':{'status':'ambiguous','candidate_cast_ids':['c1','c2']}}]},ctx)
