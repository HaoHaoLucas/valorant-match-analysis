import copy

import pytest
from PIL import Image

from src.vod_enrichment import smoke_context_training as training, smoke_yolo, store
from src.vod_enrichment.smoke_dataset import sha256, read


def dataset(root):
    clips=[]; reviews={s: {'rows': {}} for s in ('train','val')}
    for index,split in enumerate(reviews):
        clip_id=f'clip-{split}';clips.append({'id':clip_id})
        rows=[]
        for number in range(2):
            iid=f'{split}-{number}';image=root/f'{iid}.png';Image.new('RGB',(50,50),(index,number,0)).save(image)
            source=dict(id=iid,image=image.name,image_sha256=sha256(image),split=split,width=50,height=50,
                        sequence_id=clip_id,series_id=str(index),source_video_id=str(index),source_covered=True,
                        cast_ids=[iid])
            annotations=[dict(box=[1,1,10,10],class_name='moving_marker',phase='moving',instance_id=iid,
                              occlusion='none',center_readable=True),
                         dict(box=[20,20,30,30],class_name='player_icon',phase='unknown',instance_id=iid+'p',
                              occlusion='none',center_readable=True)]
            record=dict(id=iid,image_sha256=source['image_sha256'],status='confirmed',fully_checked=True,
                        reviewer='fixture',reviewer_type='human',reviewed_at='2026-10-19T00:00:00Z',
                        note='',annotations=annotations,temporal_notes=[])
            if number: record.update(status='uncertain',note='No readable minimap',fully_checked=False,annotations=[])
            rows.append(source);reviews[split]['rows'][iid]=record
        store.atomic_json(root/'clips'/clip_id/'frames.json', {'images':rows})
        store.atomic_json(root/f'{split}-human-reviews.json',reviews[split])
    store.atomic_json(root/'selection.json',{'clips':clips})
    return reviews


def test_pending_frames_block_training_before_gpu_import(tmp_path):
    dataset(tmp_path);(tmp_path/'train-human-reviews.json').unlink()
    with pytest.raises(ValueError,match='await human review'):training.train(tmp_path)
    assert not (tmp_path/'datasets').exists()
    assert not (tmp_path/'context-training-request.json').exists()


def test_snapshot_excludes_uncertain_and_preserves_old_snapshot(tmp_path):
    reviews=dataset(tmp_path);frozen=training.freeze(tmp_path);manifest=read(frozen/'manifest.json')
    assert len(manifest['rows'])==2 and len(manifest['excluded'])==2
    assert manifest['classes']==['moving_marker','player_icon']
    assert training.freeze(tmp_path)==frozen
    old_hash=sha256(frozen/'manifest.json')
    reviews['train']['rows']['train-0']['annotations'][0]['box']=[2,2,12,12]
    store.atomic_json(tmp_path/'train-human-reviews.json',reviews['train'])
    revised=training.freeze(tmp_path)
    assert revised!=frozen and sha256(frozen/'manifest.json')==old_hash


def test_series_cannot_cross_dataset_splits(tmp_path):
    dataset(tmp_path);path=tmp_path/'clips/clip-val/frames.json';value=read(path)
    for row in value['images']:row['series_id']='0'
    store.atomic_json(path,value)
    with pytest.raises(ValueError,match='leaks'):training.freeze(tmp_path)


def test_context_weights_require_explicit_role_and_cannot_replace_body_model(tmp_path):
    weights=tmp_path/'candidate.pt';weights.write_bytes(b'fixture')
    metadata=dict(role='omen_context',classes=['player_icon','moving_marker'],weights=str(weights),model_sha256=sha256(weights))
    path=tmp_path/'model.json';store.atomic_json(path,metadata)
    assert smoke_yolo.model_metadata(path,role='omen_context')['classes']==metadata['classes']
    with pytest.raises(ValueError):smoke_yolo.model_metadata(path)
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):smoke_yolo.model_metadata(path,role='omen_context')
