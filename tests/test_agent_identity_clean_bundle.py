import copy
import json

import pytest
from PIL import Image

from test_agent_identity_bundle_loader import bundle
from src.vod_enrichment.agent_identity_bundle_loader import file_sha256,AgentIdentityBundleDataset,compact_square_rgb128_v1,pixel_sha256
from src.vod_enrichment.agent_identity_clean_bundle import build,deduplicate
from src.vod_enrichment.agent_identity_veto_refresh import assign_targets


def setup(bundle,tmp_path):
    path,m=bundle;m['experimental_classes']=m['target_agents']+['non_player']
    for i,agent in enumerate(a for a in m['target_agents'] if a not in ('omen','jett')):
        row=copy.deepcopy(m['samples'][1]);im=Image.new('RGB',(8,8),(50+i,90,120));standard=compact_square_rgb128_v1(im)
        native=tmp_path/f'added-{i}.png';scaled=tmp_path/f'added-{i}-128.png';im.save(native);standard.save(scaled)
        row.update(sample_id=f'added-{i}',agent=agent,group_id=f'added-{i}',native_crop_path=native.name,
            native_crop_sha256=file_sha256(native),native_pixel_sha256=pixel_sha256(im),crop_path=scaled.name,
            crop_sha256=file_sha256(scaled),pixel_sha256=pixel_sha256(standard))
        m['samples'].append(row)
    for r in m['samples']:assign_targets(r,m['experimental_classes'])
    path.write_text(json.dumps(m))
    recrop=tmp_path/'recrop.json';recrop.write_text(json.dumps(dict(parent_manifest_sha256=file_sha256(path))))
    samples=[]
    for r in m['samples']:
        if r['split']!='train':continue
        q={k:r.get(k) for k in ('sample_id','agent','trust','split','pool','group_id','identity_mask','readability_mask','readability')}
        q.update(old_native_sha256=r['native_crop_sha256'],identity_training_eligible=r['identity_mask'],
                 recrop_status='preserved',quality=dict(status='no_blur_flag'))
        samples.append(q)
    j=next(q for q in samples if q['sample_id']=='1')
    crop=tmp_path/'recropped.png'
    with Image.open(tmp_path/'native1.png') as im:im.crop((1,1,7,7)).save(crop)
    j.update(recrop_status='candidate',candidate_native_sha256=file_sha256(crop))
    j['quality'].update(native_path=str(crop),native_sha256=file_sha256(crop))
    qpath=tmp_path/'quality.json'
    quality=dict(parent_manifest_path=str(recrop),parent_manifest_sha256=file_sha256(recrop),samples=samples)
    qpath.write_text(json.dumps(quality))
    return path,qpath,quality


def test_merge_replaces_selected_pixels_and_preserves_heldout_and_readability(bundle,tmp_path):
    parent,qpath,quality=setup(bundle,tmp_path)
    old=json.loads(parent.read_text());before=file_sha256(parent)
    negative=next(r for r in quality['samples'] if r['sample_id']=='2')
    negative.update(identity_training_eligible=False,quality_review=dict(decision='too_blurry'))
    qpath.write_text(json.dumps(quality))
    report=build(parent,qpath,tmp_path/'clean')
    assert report['train_rows']==30 and report['development_rows']==1 and report['new_crop_rows']==1
    m=json.loads((tmp_path/'clean/manifest.json').read_text());rows={r['sample_id']:r for r in m['samples']}
    assert rows['5']==old['samples'][5] and rows['6']==old['samples'][6]
    assert rows['2']['agent']=='non_player' and rows['2']['split'] is None and not rows['2']['identity_mask']
    assert rows['2']['cleaning_parent_allocation']['split']=='train'
    assert rows['3']['readability_mask'] and rows['4']['readability_mask']
    assert not rows['3']['identity_mask'] and not rows['4']['identity_mask']
    assert rows['1']['native_crop_sha256']==file_sha256(tmp_path/'recropped.png')
    assert file_sha256(parent)==before
    ds=AgentIdentityBundleDataset(tmp_path/'clean/manifest.json',allow_weak=True)
    assert len(ds)==30 and ds[0]['image'].shape==(3,128,128)
    with pytest.raises(ValueError,match='fresh'):build(parent,qpath,tmp_path/'clean')


@pytest.mark.parametrize('fault',['ancestry','missing_row','label','pixel','missing_class'])
def test_invalid_overlay_or_lost_class_blocks_training_bundle(bundle,tmp_path,fault):
    parent,qpath,q=setup(bundle,tmp_path)
    if fault=='ancestry':q['parent_manifest_sha256']='wrong'
    if fault=='missing_row':q['samples'].pop()
    if fault=='label':q['samples'][0]['agent']='jett'
    if fault=='pixel':(tmp_path/'recropped.png').write_bytes(b'changed')
    if fault=='missing_class':
        row=next(r for r in q['samples'] if r['sample_id']=='1');row['recrop_status']='quarantined';row['identity_training_eligible']=False
    qpath.write_text(json.dumps(q))
    with pytest.raises(ValueError):build(parent,qpath,tmp_path/'invalid')


def test_new_standard_duplicates_protect_heldout_and_conflicts():
    def row(sid,split,agent,native,standard,trust='public_weak'):
        return dict(sample_id=sid,split=split,pool='weak_train' if split=='train' else 'development',agent=agent,
                    native_pixel_sha256=native,pixel_sha256=standard,trust=trust,training_eligible=split=='train')
    dev=row('dev','development','omen','dev','shared','human');original=copy.deepcopy(dev)
    leak=row('leak','train','jett','different','shared')
    conflict_a=row('a','train','omen','conflict','a');conflict_b=row('b','train','jett','conflict','b')
    human=row('human','train','omen','human','same','human');weak=row('weak','train','omen','weak','same')
    deduplicate([leak,dev,conflict_a,conflict_b,weak,human])
    assert dev==original and human['split']=='train'
    assert all(r['split'] is None for r in (leak,conflict_a,conflict_b,weak))
