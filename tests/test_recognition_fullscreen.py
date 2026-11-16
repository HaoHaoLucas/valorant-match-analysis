from copy import deepcopy
from src.vod_enrichment.recognition_fullscreen import fresh_reading,canonical_name
from src.vod_enrichment.recognition_fullscreen import evaluate
from src.vod_enrichment.recognition_review import sha,read
from src.vod_enrichment import store
import pytest


def test_cached_ocr_cannot_supply_new_confirmation_and_original_evidence_is_preserved():
    raw=dict(video_ms=200,slots=[dict(name=dict(value='Cryo',score=.99,observed_at_ms=0),agent={'value':'viper'})])
    before=deepcopy(raw)
    result=fresh_reading(raw,{'cryo':{'canonical':'Cryocells'}})
    assert result['slots'][0]['name']['value'] is None
    assert raw==before


def test_only_verified_exact_alias_is_applied_to_fresh_ocr():
    aliases={'cryo':{'canonical':'Cryocells'}}
    raw=dict(video_ms=200,slots=[dict(name=dict(value='Cryo',score=.99,observed_at_ms=200))])
    result=fresh_reading(raw,aliases)
    assert result['slots'][0]['name']['value']=='Cryocells'
    assert result['slots'][0]['name']['raw_value']=='Cryo'
    assert canonical_name('Cry',aliases)=='Cry'


@pytest.mark.parametrize('fps',[5,15])
def test_unlabeled_death_outputs_never_become_false_event_accuracy(tmp_path,monkeypatch,fps):
    root=tmp_path/'root';out=tmp_path/'output'
    store.atomic_json(root/'reference/human-manifest.json',dict(samples=[dict(sample_id='a',task='hud_life',
        slot_id='left-1',map_id='270-m1',player_name='alpha',annotation_video_ms=0,life_state='alive')]))
    store.atomic_json(out/'input-current.json',dict(authoritative_imports={'batch':'reference'}))
    player=dict(player_uid='p',name='alpha')
    observations=[]
    for pts,state in [(0,'alive'),(200,'dead')]:
        slot=dict(legacy_binding=player,candidate_binding=player,raw={})
        slot.update({k:dict(value=state,reason='fixture') for k in ('legacy_slot','candidate_slot','legacy_named','candidate_named')})
        observations.append(dict(video_ms=pts,slots=[slot]))
    path=out/'clip.json';store.atomic_json(path,dict(clip_id='a',source_sample_id='a',map_id='270-m1',fps=fps,observations=observations))
    store.atomic_json(out/'predictions.json',dict(clips=[dict(path=str(path),sha256=sha(path))]))
    monkeypatch.setattr('src.vod_enrichment.recognition_fullscreen.roster_for',lambda mid:([],{},{}))
    evaluate(root,out)
    report=read(out/'report.json')
    assert report['false_death_events'] is None
    assert report['whole_clip_death_precision'] is None
    assert report['whole_clip_death_recall'] is None
    assert report['errors']==[]
    if fps==15:assert report['endpoint_confusion']=={}
