from copy import deepcopy
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.vod_enrichment.hud_resource_blind import prepare,import_reviews,check_allocation
from src.vod_enrichment.recognition_review import read,sha


@pytest.fixture
def packet(tmp_path):
    allocation=read(Path(__file__).resolve().parents[1]/'src/vod_enrichment/recognition_source_splits.json')
    source=next(s for s in allocation['sources'] if s['split']=='calibration')
    image=tmp_path/'source.png';cv2.imwrite(str(image),np.zeros((1080,1920,3),np.uint8))
    receipt=tmp_path/'frames.json'
    receipt.write_text(json.dumps(dict(source=source,predictions_run=False,frames=[dict(path=str(image),
        sha256=sha(image),video_ms=1000,map_number=1,map_name_hint='abyss',round_hint=1)])))
    output=tmp_path/'packets';assert prepare(receipt,output)==dict(cards=10,packets=1)
    return output/'batch-001'


def test_blind_packet_has_no_predictions_and_uses_unique_draft_keys(packet):
    data=read(packet/'review-manifest.json')
    assert data['blind'] and all(s['prediction_seen'] is False for s in data['samples'])
    assert all(f['value'] is None for s in data['samples'] for f in s['fields'].values())
    page=(packet/'review.html').read_text(encoding='utf-8')
    assert 'original.samples[0].unit_id' in page and 'blind-active' in page


def test_import_requires_human_context_and_never_scores(packet,tmp_path):
    data=read(packet/'review-manifest.json');s=data['samples'][0]
    s.update(review_status='confirmed',reviewer='synthetic-test')
    s['labels']['health']=dict(readable=True,value=75,verified=True,validity='applicable')
    incoming=tmp_path/'reviewed.json';incoming.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='context'):import_reviews(packet,incoming,tmp_path/'bad')
    s['context_labels']=dict(round_num=2,phase='active',verified=True)
    incoming.write_text(json.dumps(data));out=tmp_path/'import'
    assert import_reviews(packet,incoming,out)==dict(cards=1,scored=False)
    refs=read(out/'field-references.json')
    assert refs['references'][0]['event_block'].endswith(':r2')
    assert refs['references'][0]['labels']['health']['prediction_seen'] is False
    assert not (out/'feedback.json').exists()


def test_blind_provenance_and_training_allocation_cannot_be_bypassed(packet,tmp_path):
    data=read(packet/'review-manifest.json');source=deepcopy(data['source']);source['split']='train'
    with pytest.raises(ValueError,match='allocation'):check_allocation(source)
    data['samples'][0]['prediction_seen']=True
    incoming=tmp_path/'changed.json';incoming.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Protected'):import_reviews(packet,incoming,tmp_path/'bad')


def test_assisted_upgrade_preserves_human_labels_and_import_records_exposure(packet,tmp_path):
    from src.vod_enrichment.hud_resource_assisted import upgrade
    data=read(packet/'review-manifest.json');s=data['samples'][0]
    s.update(review_status='confirmed',reviewer='synthetic-human')
    s['labels']['health']=dict(readable=True,value=83,verified=True,validity='applicable')
    (packet/'review-manifest.json').write_text(json.dumps(data))
    slots=[]
    for sample in data['samples']:
        fields=deepcopy(sample['fields']);fields['health']['value']=100
        fields['credits']['value']=0
        slots.append(dict(slot_index=sample['slot_index'],agent=None,card=sample['card'],fields=fields))
    predictions=tmp_path/'predictions.json'
    predictions.write_text(json.dumps(dict(source=data['source'],rows=[dict(observation=dict(video_ms=1000,
        slots=slots,layout={'value':'active'}),raw={'slots':[{'card_status':'active_bar_candidate'}]*10})])))
    assert upgrade(packet.parent,predictions)==dict(cards=10)
    new=read(packet/'review-manifest.json')
    assert new['blind'] is False and new['prediction_seen'] is True
    assert new['samples'][0]['fields']['credits']['value']==0
    assert new['samples'][0]['labels']['health']['value']==83
    assert len(list((packet/'backups').glob('*/review.html')))==1
    incoming=tmp_path/'reviewed.json';incoming.write_text(json.dumps(new));output=tmp_path/'import'
    assert import_reviews(packet,incoming,output)==dict(cards=1,scored=False)
    ref=read(output/'field-references.json')['references'][0]
    assert ref['labels']['health']['prediction_seen'] is True
    assert ref['event_block'] is None  # A timestamp hint is not a confirmed round.


def test_weapon_reference_accepts_fixed_guns_but_rejects_chamber_skills(packet,tmp_path):
    data=read(packet/'review-manifest.json')
    for s in data['samples']:
        s['fields']['weapon']=deepcopy(s['fields']['health'])
        s['labels']['weapon']=dict(readable=None,value=None,verified=False,validity='uncertain')
    (packet/'review-manifest.json').write_text(json.dumps(data))
    sample=data['samples'][0];sample.update(review_status='confirmed',reviewer='synthetic')
    sample['context_labels']=dict(round_num=1,phase='active',verified=True)
    sample['labels']['weapon'].update(readable=True,value='tour_de_force',verified=True,validity='applicable')
    incoming=tmp_path/'reviewed.json';incoming.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='weapon label'):import_reviews(packet,incoming,tmp_path/'bad')
    sample['labels']['weapon']['value']='bandit';incoming.write_text(json.dumps(data))
    assert import_reviews(packet,incoming,tmp_path/'good')['cards']==1
