import copy
import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from src.vod_enrichment.agent_identity_quality import measure, classify, run, import_review
from src.vod_enrichment.agent_identity_recrop import digest


def texture():
    yy,xx=np.mgrid[:32,:32]
    gray=np.where((xx//3+yy//4)%2,210,40).astype(np.uint8)
    return Image.fromarray(np.repeat(gray[:,:,None],3,axis=2))


def test_blur_loses_central_detail_without_relying_on_size():
    im=texture();blurred=im.filter(ImageFilter.GaussianBlur(4))
    sharp,soft=measure(im),measure(blurred)
    assert sharp['native_side']==soft['native_side']==32
    assert classify(sharp)[0]=='no_blur_flag'
    assert classify(soft)[0]=='blur_suspect'
    assert sharp['central_detail']>soft['central_detail']*5


def test_sharp_outer_ring_cannot_rescue_blank_face():
    yy,xx=np.mgrid[:32,:32];ring=((xx-15.5)**2+(yy-15.5)**2)>14**2
    image=np.full((32,32,3),100,np.uint8);image[ring]=255
    assert classify(measure(Image.fromarray(image)))[0]=='blur_suspect'


def test_small_but_detailed_is_review_not_automatic_blur_exclusion():
    image=texture().resize((14,14),Image.Resampling.NEAREST)
    status,reasons=classify(measure(image))
    assert status=='low_detail_review' and 'small_native_image' in reasons


def fixture(tmp_path):
    records=[]
    for i in range(4):
        image=texture() if i%2==0 else texture().filter(ImageFilter.GaussianBlur(4))
        path=tmp_path/f'{i}.png';image.save(path)
        records.append(dict(sample_id=str(i),agent='sova',trust='human' if i==1 else 'public_weak',
            readability='readable' if i==1 else None,identity_mask=True,split='train',group_id='a',
            pool='strong_train' if i==1 else 'weak_train',recrop_status='candidate' if i<3 else 'quarantined',
            old_native_path=str(path),old_native_sha256=digest(path),candidate_native_path=path.name,
            candidate_native_sha256=digest(path),identity_training_eligible=i<3))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(version='anchored-edge-recrop-3',samples=records)))
    follows=tmp_path/'followups.json';follows.write_text(json.dumps(dict(examples=[dict(sample_id='2',geometry_accepted=False)])))
    return manifest,follows,records


def test_screen_preserves_sources_labels_geometry_and_reports_conflicts(tmp_path):
    manifest,follows,records=fixture(tmp_path)
    hashes={str(p):digest(p) for p in tmp_path.glob('*.png')}
    out=tmp_path/'screen';result=run(manifest,out,follows)
    rows={r['sample_id']:r for r in json.loads((out/'manifest.json').read_text())['samples']}
    assert result['quality_counts']['blur_suspect']==2
    assert result['human_readable_conflicts']==['1']
    assert rows['0']['identity_training_eligible']
    assert all(not rows[str(i)]['identity_training_eligible'] for i in (1,2,3))
    for original in records:
        assert all(rows[original['sample_id']][k]==original[k] for k in ('agent','trust','readability','identity_mask','split','group_id','pool'))
    assert all(digest(p)==h for p,h in hashes.items())
    with pytest.raises(ValueError,match='fresh'):run(manifest,out,follows)
    (tmp_path/'0.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):run(manifest,tmp_path/'tampered',follows)


def test_review_clears_only_blur_and_keeps_unreviewed_and_geometry_gates(tmp_path):
    manifest,follows,_=fixture(tmp_path);out=tmp_path/'screen';run(manifest,out,follows)
    batch=out/'manifest.json';rows=json.loads(batch.read_text())['samples']
    review=dict(version='avatar-quality-review-1',manifest_sha256=digest(batch),samples=[
        dict(sample_id=r['sample_id'],quality_token=r['quality_token'],decision='readable') for r in rows if r['sample_id']!='0'])
    path=tmp_path/'review.json';path.write_text(json.dumps(review))
    result=import_review(batch,path,tmp_path/'imported');assert result['reviewed']==3
    updated={r['sample_id']:r for r in json.loads((tmp_path/'imported/manifest.json').read_text())['samples']}
    assert updated['1']['identity_training_eligible'] and updated['1']['readability']=='readable'
    assert updated['0']['quality_review'] is None
    assert all(not updated[str(i)]['identity_training_eligible'] for i in (2,3))
    assert updated['1']['quality_review']['prediction_seen']


@pytest.mark.parametrize('mutation',['batch','token','duplicate','unknown','decision','pixels'])
def test_review_rejects_wrong_batch_identity_or_changed_pixels(tmp_path,mutation):
    manifest,follows,_=fixture(tmp_path);out=tmp_path/'screen';run(manifest,out,follows)
    batch=out/'manifest.json';r=json.loads(batch.read_text())['samples'][0]
    item=dict(sample_id=r['sample_id'],quality_token=r['quality_token'],decision='too_blurry')
    review=dict(version='avatar-quality-review-1',manifest_sha256=digest(batch),samples=[item])
    if mutation=='batch':review['manifest_sha256']='bad'
    if mutation=='token':item['quality_token']='bad'
    if mutation=='duplicate':review['samples'].append(copy.deepcopy(item))
    if mutation=='unknown':item['sample_id']='missing'
    if mutation=='decision':item['decision']='unknown'
    if mutation=='pixels':Image.new('RGB',(32,32)).save(r['quality']['native_path'])
    path=tmp_path/'review.json';path.write_text(json.dumps(review))
    with pytest.raises(ValueError):import_review(batch,path,tmp_path/'imported')


def test_explicit_clear_restores_machine_gate_on_reimport(tmp_path):
    manifest, follows, _ = fixture(tmp_path)
    run(manifest, tmp_path / 'screen', follows)
    batch = tmp_path / 'screen/manifest.json'
    row = next(r for r in json.loads(batch.read_text())['samples'] if r['sample_id'] == '1')
    for decision in ('readable', 'clear'):
        packet = dict(version='avatar-quality-review-1', manifest_sha256=digest(batch),
                      samples=[dict(sample_id='1', quality_token=row['quality_token'], decision=decision)])
        review = tmp_path / 'review.json'
        review.write_text(json.dumps(packet))
        out = tmp_path / decision
        import_review(batch, review, out)
        batch = out / 'manifest.json'
        row = next(r for r in json.loads(batch.read_text())['samples'] if r['sample_id'] == '1')
        assert row['identity_training_eligible'] == (decision == 'readable')
    assert row['quality_review'] is None
