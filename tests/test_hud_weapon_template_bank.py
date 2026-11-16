import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.vod_enrichment.hud_weapon_template_bank import build
from src.vod_enrichment.hud_weapons import WeaponReader
from src.vod_enrichment.recognition_review import read,sha


def training_fixture(tmp_path):
    image=np.zeros((32,90,3),np.uint8);image[5:12,20:60]=255;image[12:25,45:53]=255
    crop=tmp_path/'crop.png';cv2.imwrite(str(crop),image)
    evidence=dict(path=str(crop),image_sha256=sha(crop))
    unit=dict(asset_id='synthetic',video_ms=0,slot_index=0,map_id='270-m1',split='train',round_num=1,
        event_block='270-m1:r1',fields={'weapon':{'crop':evidence}},frame=dict(path=str(crop),sha256=sha(crop)))
    batch=tmp_path/'batch';batch.mkdir();(batch/'review-manifest.json').write_text(json.dumps({'samples':[unit]}))
    ref=dict(asset_id='synthetic',video_ms=0,slot_index=0,map_id='270-m1',split='train',event_block='270-m1:r1',
        labels={'weapon':dict(value='classic',readable=True,validity='applicable',verified=True,reviewer='synthetic-human',
        reviewer_type='human',label_source='human_video',crop_sha256=sha(crop))})
    reference=tmp_path/'refs.json';reference.write_text(json.dumps({'references':[ref]}))
    assets=tmp_path/'assets.json';assets.write_text(json.dumps({'assets':[]}))
    return batch,reference,assets,crop


def test_bank_loads_only_verified_training_pixels_and_keeps_provenance(tmp_path):
    batch,reference,assets,crop=training_fixture(tmp_path)
    result=build(batch,reference,assets,tmp_path/'bank')
    reader=WeaponReader(result['path'],'fixture-layout')
    assert reader.pin['human_broadcast_templates']==1
    assert reader.broadcast_templates[0]['weapon_id']=='classic'
    assert reader.broadcast_templates[0]['reference_sha256']==sha(reference)
    assert len(read(result['path'])['broadcast_templates'])==1
    cv2.imwrite(str(crop),np.zeros((32,90,3),np.uint8))
    with pytest.raises(ValueError,match='pixels drift'):WeaponReader(result['path'],'fixture-layout')


@pytest.mark.parametrize('change',['calibration','unverified','skill'])
def test_calibration_suggestions_and_chamber_skills_cannot_enter_bank(tmp_path,change):
    batch,reference,assets,_=training_fixture(tmp_path);refs=read(reference);manifest=read(batch/'review-manifest.json')
    if change=='calibration':refs['references'][0]['split']='calibration';manifest['samples'][0]['split']='calibration'
    elif change=='unverified':refs['references'][0]['labels']['weapon']['verified']=False
    else:refs['references'][0]['labels']['weapon']['value']='tour_de_force'
    reference.write_text(json.dumps(refs));(batch/'review-manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):build(batch,reference,assets,tmp_path/'bad-bank')
