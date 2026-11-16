import copy
import json

import pytest

from src.vod_enrichment import smoke_body_pilot as pilot
from src.vod_enrichment import smoke_body_review as review


def setup_packet(tmp_path,monkeypatch):
    from PIL import Image
    monkeypatch.setattr(pilot,'ROOT',tmp_path);monkeypatch.setattr(review,'ROOT',tmp_path)
    root=tmp_path/'body-pilot';root.mkdir();(tmp_path/'images').mkdir()
    sources=[]
    for i,split in enumerate(('train','train','val')):
        image=tmp_path/'images'/f'{i}.png';Image.new('RGB',(64,64),(i,0,0)).save(image)
        sources.append(dict(id=str(i),image=f'images/{i}.png',image_sha256=review.sha256(image),
                            map_id=f'{i}-m1',round_num=1,split=split,width=64,height=64,
                            series_id=str(i),asset_id=str(i),video_ms=1000,crop=[0,0,64,64]))
    (root/'selection.json').write_text(json.dumps(dict(images=sources)))
    (root/'manual-review.json').write_text(json.dumps({str(i):[[20,20,10]] for i in range(3)}))
    page=review.export(root,[0,1],clips=False);packet=review.read(page.parent/'packet.json')
    record=dict(id='0',image_sha256=sources[0]['image_sha256'],status='confirmed',reviewer='test fixture',
                reviewer_type='human',reviewed_at='2026-10-16T01:00:00Z',fully_checked=True,note='',
                annotations=[dict(box=[2,3,23,17],occlusion='partial',instance_id='')])
    payload=dict(version=review.VERSION,packet_id=packet['packet_id'],reviews=[record])
    path=tmp_path/'review.json'
    return root,path,payload


def send(path,payload,root):
    path.write_text(json.dumps(payload))
    return review.import_review(path,root)


def test_rectangular_human_corrections_create_new_snapshot_without_rewriting_ai_or_old_snapshot(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    old=pilot.freeze(root);old_hash=review.sha256(old/'manifest.json');ai_hash=review.sha256(root/'manual-review.json')
    assert send(path,payload,root)['imported']==1
    assert send(path,payload,root)['imported']==0
    new=pilot.freeze(root);manifest=pilot.verify(new)
    assert new!=old
    assert manifest['rows'][0]['boxes']==[[2,3,23,17]]
    assert manifest['rows'][0]['reviewer_type']=='human'
    assert review.sha256(old/'manifest.json')==old_hash
    assert review.sha256(root/'manual-review.json')==ai_hash


def test_uncertain_is_excluded_not_a_negative(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    payload['reviews'][0].update(status='uncertain',fully_checked=False,note='Cannot distinguish moving marker')
    send(path,payload,root)
    manifest=pilot.verify(pilot.freeze(root))
    assert '0' in manifest['excluded_ids']
    assert not any(r['id']=='0' for r in manifest['rows'])


@pytest.mark.parametrize('update',[
    {'status':'draft'}, {'image_sha256':'wrong'}, {'fully_checked':False},
    {'status':'negative'}, {'status':'uncertain','note':''}, {'reviewer':''},
    {'reviewed_at':'2026-10-16'},
    {'annotations':[dict(box=[0,0,float('nan'),10],occlusion='none')]},
    {'annotations':[dict(box=[0,0,90,10],occlusion='none')]},
])
def test_invalid_reviews_never_change_registry(tmp_path,monkeypatch,update):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    payload['reviews'][0].update(update)
    with pytest.raises(ValueError):send(path,payload,root)
    assert not (root/'human-reviews.json').exists()


def test_stale_same_packet_and_foreign_packet_cannot_overwrite_corrections(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    send(path,payload,root)
    earlier=copy.deepcopy(payload);earlier['reviews'][0]['annotations'][0]['box']=[0,0,10,10]
    with pytest.raises(ValueError,match='Stale'):send(path,earlier,root)
    assert review.human_records(root)['0']['annotations'][0]['box']==[2,3,23,17]


def test_train_only_packet_and_import_membership(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='Training'):review.export(root,[2],clips=False)
    payload['reviews'][0]['id']='2'
    with pytest.raises(ValueError,match='not in packet'):send(path,payload,root)


def test_atomic_import_rejects_entire_batch_if_any_frame_is_invalid(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    bad=copy.deepcopy(payload['reviews'][0]);bad['id']='1';bad['image_sha256']='changed'
    payload['reviews'].append(bad)
    with pytest.raises(ValueError):send(path,payload,root)
    assert not (root/'human-reviews.json').exists()


def test_next_batch_skips_human_reviews_validation_and_excluded_drafts(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    assert set(review.next_indices(root,30))=={0,1}
    send(path,payload,root)
    assert review.next_indices(root,30)==[1]
    drafts=review.read(root/'manual-review.json');drafts['1']=None
    (root/'manual-review.json').write_text(json.dumps(drafts))
    with pytest.raises(ValueError,match='All admitted'):review.next_indices(root,30)


def test_validation_review_is_separate_and_never_moves_labels_to_train(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    send(path,payload,root)
    train_hash=review.sha256(root/'human-reviews.json')
    old=pilot.freeze(root);old_manifest=pilot.verify(old)
    assert review.next_indices(root,200,split='val')==[2]
    page=review.export(root,[2],clips=False,split='val')
    packet=review.read(page.parent/'packet.json')
    assert packet['review_split']=='val'
    payload['packet_id']=packet['packet_id']
    payload['reviews'][0].update(id='2',image_sha256=packet['images'][0]['image_sha256'])
    assert send(path,payload,root)['imported']==1
    assert send(path,payload,root)['imported']==0
    assert review.sha256(root/'human-reviews.json')==train_hash
    assert set(review.human_records(root,'val'))=={'2'}
    manifest=pilot.verify(pilot.freeze(root))
    assert [r for r in manifest['rows'] if r['split']=='train']==[r for r in old_manifest['rows'] if r['split']=='train']
    val=next(r for r in manifest['rows'] if r['id']=='2')
    assert val['split']=='val' and val['boxes']==[[2,3,23,17]]
    assert 'validation_human_reviews_sha256' in manifest
    assert pilot.verify(old)==old_manifest


def test_validation_packets_reject_cross_split_records_and_final_holdout(tmp_path,monkeypatch):
    root,path,payload=setup_packet(tmp_path,monkeypatch)
    with pytest.raises(ValueError):review.export(root,[0],clips=False,split='val')
    with pytest.raises(ValueError,match='holdout'):review.export(root,[2],clips=False,split='test')
    with pytest.raises(ValueError,match='holdout'):review.next_indices(root,30,split='test')
    source=review.read(root/'selection.json')['images'][2]
    record=payload['reviews'][0]|dict(id='2',image_sha256=source['image_sha256'])
    with pytest.raises(ValueError,match='split'):review.validate_record(record,source)
    with pytest.raises(ValueError,match='holdout'):review.validate_record(record,source|dict(split='test'),'test')
