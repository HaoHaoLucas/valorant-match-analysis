import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.vod_enrichment.recognition_review import sha,read
from src.vod_enrichment.hud_weapon_evaluate import compare


def test_crop_rebinding_preserves_human_value_and_rejects_non_native_pixels(tmp_path):
    image=np.full((20,30,3),90,np.uint8);frame=tmp_path/'frame.png';cv2.imwrite(str(frame),image)
    paths=[]
    for name,height in [('old',5),('new',10)]:
        crop=tmp_path/f'{name}.png';cv2.imwrite(str(crop),image[:height,:10])
        evidence=dict(path=str(crop),image_sha256=sha(crop),box_px=[0,0,10,height])
        row=dict(frame=dict(path=str(frame),sha256=sha(frame)),observation=dict(asset_id='fixture',video_ms=0,
            layout={'value':'active'},slots=[dict(slot_index=0,screen_side='left',fields={'weapon':dict(value='classic',crop=evidence)})]))
        path=tmp_path/f'{name}.json';path.write_text(json.dumps(dict(rows=[row])));paths.append(path)
    reference=tmp_path/'reference.json';reference.write_text(json.dumps(dict(references=[dict(asset_id='fixture',video_ms=0,
        slot_index=0,labels={'weapon':dict(value='classic',verified=True,readable=True,validity='applicable',reviewer='synthetic',
        reviewer_type='human',label_source='human_video',crop_sha256=sha(tmp_path/'old.png'))})])))
    original=reference.read_bytes();result=compare(*paths,reference,tmp_path/'evaluation')
    assert result['candidate']['fields']['weapon']['all']['accuracy']==1
    rebound=read(tmp_path/'evaluation/aligned-references.json')['references'][0]['labels']['weapon']
    assert rebound['value']=='classic' and rebound['original_reference_crop_sha256']==sha(tmp_path/'old.png')
    assert reference.read_bytes()==original
    cv2.imwrite(str(tmp_path/'new.png'),np.zeros((10,10,3),np.uint8))
    data=read(paths[1]);data['rows'][0]['observation']['slots'][0]['fields']['weapon']['crop']['image_sha256']=sha(tmp_path/'new.png')
    paths[1].write_text(json.dumps(data))
    with pytest.raises(ValueError,match='not native'):compare(*paths,reference,tmp_path/'bad-evaluation')
