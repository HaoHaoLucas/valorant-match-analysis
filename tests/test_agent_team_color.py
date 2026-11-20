from pathlib import Path
import json
import numpy as np
import pytest
from PIL import Image
import torch
from src.vod_enrichment.agent_team_color import (CLASSES,FORMAT,ColorCNN,TeamColor,decide,
    validate_manifest,snapshot,train,evaluate)
from src.vod_enrichment.agent_identity_bundle_loader import PREPROCESSING_CONTRACT,compact_square_rgb128_v1,file_sha256,pixel_sha256


def fixture_manifest(tmp_path):
    rows=[]
    for i,color in enumerate(CLASSES):
        native=Image.new('RGB',(8,8),(220,10,30) if color=='red' else (10,220,190))
        native.save(tmp_path/f'n{i}.png');standard=compact_square_rgb128_v1(native);standard.save(tmp_path/f's{i}.png')
        rows.append(dict(sample_id=str(i),color=color,target=i,split='train',trust='public_weak',group_id='family',
            native_path=str(tmp_path/f'n{i}.png'),standard_path=str(tmp_path/f's{i}.png'),
            native_sha256=file_sha256(tmp_path/f'n{i}.png'),standard_sha256=file_sha256(tmp_path/f's{i}.png'),
            native_pixel_sha256=pixel_sha256(native),standard_pixel_sha256=pixel_sha256(standard)))
    return dict(format='team-color-data-v1',class_order=list(CLASSES),preprocessing_contract=PREPROCESSING_CONTRACT,samples=rows)


def test_unknown_is_only_fixed_abstention_not_training_class():
    assert decide({'red':.5,'teal':.5})['color'] is None
    assert decide({'red':.95,'teal':.05})['color']=='red'
    assert decide({'red':.05,'teal':.95})['color']=='teal'
    assert not decide({'red':.95,'teal':.05})['calibrated']
    for kwargs in [dict(threshold=float('nan')),dict(margin=float('inf'))]:
        with pytest.raises(ValueError):decide({'red':.95,'teal':.05},**kwargs)
    with pytest.raises(ValueError):decide({'red':.9,'teal':.9})
    with pytest.raises(ValueError):decide({'red':1.,'unknown':0.})


def test_manifest_and_standard_are_semantically_verified(tmp_path):
    manifest=fixture_manifest(tmp_path)
    rows,images=snapshot(manifest,'train')
    assert images.shape==(2,3,128,128) and len(rows)==2
    manifest['samples'][0]['target']=1
    with pytest.raises(ValueError,match='semantic'):validate_manifest(manifest)
    manifest['samples'][0]['target']=0
    bad=Image.new('RGB',(128,128),(20,30,40));bad.save(tmp_path/'s0.png')
    manifest['samples'][0].update(standard_sha256=file_sha256(tmp_path/'s0.png'),standard_pixel_sha256=pixel_sha256(bad))
    with pytest.raises(ValueError,match='preprocessing'):snapshot(manifest,'train')


def test_family_holdout_never_enters_train_even_duplicate_pixels(tmp_path):
    manifest=fixture_manifest(tmp_path)
    row=dict(manifest['samples'][0],sample_id='held',split='family_diagnostic')
    manifest['samples'].append(row)
    with pytest.raises(ValueError,match='cross'):validate_manifest(manifest)
    manifest['samples'][-1]['group_id']='otherfamily'
    with pytest.raises(ValueError,match='cross'):validate_manifest(manifest)
    manifest['samples'][-1].update(trust='assistant_weak',split='train')
    with pytest.raises(ValueError,match='diagnostic only'):validate_manifest(manifest)


def test_pinned_predictor_bgr_shared_preprocessing_and_probability_metadata(tmp_path):
    model=ColorCNN();path=tmp_path/'color.pt'
    meta=dict(format=FORMAT,class_order=list(CLASSES),preprocessing_contract=PREPROCESSING_CONTRACT,
              rejection_policy=dict(threshold=.9,margin=.2))
    torch.save(dict(metadata=meta,model_state=model.state_dict()),path)
    predictor=TeamColor(path,file_sha256(path))
    captured=[]
    class Capture(torch.nn.Module):
        def forward(self,images):captured.append(images);return torch.tensor([[3.,0.]]*len(images))
    predictor.model=Capture()
    crop=np.zeros((20,20,3),dtype=np.uint8);crop[:,:,0]=10;crop[:,:,1]=30;crop[:,:,2]=200
    result=predictor.predict_batch([crop])[0]
    assert captured[0][0,0,0,0].item()==pytest.approx(200/255)
    assert result['color']=='red' and result['checkpoint_sha256']==file_sha256(path)
    assert not result['calibrated'] and not result['active_enabled']
    with pytest.raises(ValueError,match='SHA256'):TeamColor(path,'wrong')


def test_empty_bad_budget_and_existing_evaluation_rejected_before_use(tmp_path):
    with pytest.raises(ValueError,match='epochs'):train('missing',tmp_path/'train',epochs=0)
    with pytest.raises(ValueError,match='Empty'):validate_manifest(dict(format='team-color-data-v1',class_order=list(CLASSES),preprocessing_contract=PREPROCESSING_CONTRACT,samples=[]))
    out=tmp_path/'eval';out.mkdir();(out/'report.json').write_text('preserve')
    with pytest.raises(ValueError,match='empty evaluation'):evaluate('missing','missing',out)
    assert (out/'report.json').read_text()=='preserve'
