import copy
import hashlib
import json

import pytest

from src.vod_enrichment.agent_identity_data import (
    MODEL_AGENTS, audit_manifest, canonical_class, group_sha256, import_review,
    create_alignment_review, protected_sha256, readiness, source_family,
)


def row(sid='a', **kw):
    r=dict(sample_id=sid,image_path='a.png',image_sha256=sid,pixel_sha256=sid,
           source_image_sha256=sid,source_id='public-v7:video',source_family='video',
           group_id='video',parent_frame=sid,series_id=None,split='train',
           agent=None,candidate_agent='jett',label_source='public_yolo',review_state='pending',
           identity_eligible=False,geometry_eligible=False,readability='unknown',
           is_player=None,prediction_seen=True,augmentation=True)
    r.update(kw)
    return r


def review(r, **kw):
    item=dict(sample_id=r['sample_id'],protected_sha256=protected_sha256(r),decision='confirm',
              agent='jett',readability='readable',is_player=True,reason='',domain='player_minimap',orientation='normal')
    item.update(kw)
    return item


def envelope(samples, **kw):
    return dict(version='agent-identity-review-1',reviewer='human',prediction_seen=True,samples=samples,**kw)


def test_vocabulary_is_separate_and_typo_mapping():
    from src.vod_enrichment.recognition_data import AGENTS
    assert len(MODEL_AGENTS)==29 and 'veto' in MODEL_AGENTS and 'miks' in MODEL_AGENTS and 'hush' not in MODEL_AGENTS
    assert len(AGENTS)==9
    assert canonical_class('Ally_Brimstione')=='brimstone'


def test_filename_family_unknown_and_augmentation():
    assert source_family('frame__11040_png.rf.abc.jpg')==('frame__11040_png','unknown-source')
    assert source_family('bim_reyna_frame__11040_png.rf.a.jpg')[1]=='bim_reyna'
    assert source_family('bim_reyna_frame__22040_png.rf.b.jpg')[1]=='bim_reyna'


def test_pending_public_no_training_or_geometry():
    m={'samples':[row()]}
    assert audit_manifest(m)['status']=='passed'
    assert audit_manifest(m,formal=True)['status']=='failed'
    assert readiness(m['samples'])['jett']['train']==0
    assert audit_manifest({'samples':[row(geometry_eligible=True)]})['status']=='failed'


@pytest.mark.parametrize('field',['series_id','source_family','group_id','parent_frame','pixel_sha256','source_image_sha256'])
def test_no_cross_split_leak(field):
    a=row('a',series_id='100');b=row('b',series_id='101',source_family='other',group_id='other',split='validation')
    b[field]=a[field]
    assert any(field+' crosses splits' in e for e in audit_manifest({'samples':[a,b]})['errors'])


def test_protected_and_unknown_sources():
    assert audit_manifest({'samples':[row(split='validation')]})['status']=='failed'
    assert audit_manifest({'samples':[row(series_id='274')]})['status']=='failed'
    assert audit_manifest({'samples':[row(series_id='270',round_num=12)]})['status']=='passed'
    assert audit_manifest({'samples':[row(series_id='270',round_num=13)]})['status']=='failed'


def test_import_keeps_truth_and_provenance_and_no_geometry():
    original={'samples':[row()]};before=copy.deepcopy(original)
    result=import_review(original,envelope([review(original['samples'][0])]))
    assert original==before
    r=result['samples'][0]
    assert r['identity_eligible'] and not r['geometry_eligible'] and r['label_source']=='public_yolo'
    assert r['candidate_agent']=='jett' and r['prediction_seen']
    with pytest.raises(ValueError,match='overwritten'):
        import_review(result,envelope([review(r)]))


@pytest.mark.parametrize('attack',[{'geometry_eligible':True},{'split':'independent_test'},{'protected_sha256':'bad'}])
def test_reject_protected_fields(attack):
    r=row();item=review(r);item.update(attack)
    with pytest.raises(ValueError): import_review({'samples':[r]},envelope([item]))


def test_nonplayer_and_unreadability_separate():
    r=row()
    negative=import_review({'samples':[r]},envelope([review(r,is_player=False)]))['samples'][0]
    assert negative['agent']=='non_player' and negative['identity_eligible']
    assert audit_manifest({'samples':[negative]})['status']=='passed'
    unreadable=import_review({'samples':[r]},envelope([review(r,readability='unreadable')]))['samples'][0]
    assert unreadable['agent'] is None and not unreadable['identity_eligible'] and unreadable['is_player']


def test_augmented_pixels_do_not_multiply_quota():
    rs=[row(str(i),agent='jett',parent_frame='same',identity_eligible=True,readability='readable',
            is_player=True,review_state='human_verified',reviewer='human') for i in range(10)]
    assert readiness(rs)['jett']['train']==1


def group_fixture(source='public-v7:video'):
    rs=[row(str(i),source_id=source,orientation='normal',domain='player_minimap') for i in range(3)]
    group=dict(source_id=source,candidate_agent='jett',representative_ids=['0','1'],
               group_sha256=group_sha256(rs),approval_allowed=not source.endswith(':unknown-source'))
    request=dict(source_id=source,candidate_agent='jett',group_sha256=group['group_sha256'],
                 reviewed_representative_ids=['0','1'],decision='approve',semantic_error=False)
    return rs,group,request


def test_group_external_is_not_individual_human_truth():
    rs,g,q=group_fixture()
    out=import_review({'samples':rs},envelope([review(r) for r in rs[:2]],groups=[q]),{'groups':[g]})
    r=out['samples'][2]
    assert r['review_state']=='external_reviewed' and r['identity_eligible']
    assert r['label_source']=='public_yolo' and not r['geometry_eligible']


def test_group_cannot_invent_unreviewed_orientation_or_domain():
    rs,g,q=group_fixture()
    rs[2].update(orientation='unknown',domain='unknown')
    g['group_sha256']=q['group_sha256']=group_sha256(rs)
    out=import_review({'samples':rs},envelope([review(r) for r in rs[:2]],groups=[q]),{'groups':[g]})
    r=out['samples'][2]
    assert r['orientation']=='unknown' and r['domain']=='unknown'
    assert not r['identity_eligible'] and r['review_state']=='external_reviewed'


def test_group_requires_all_representatives_and_hash():
    rs,g,q=group_fixture()
    with pytest.raises(ValueError,match='every representative'):
        import_review({'samples':rs},envelope([review(rs[0])],groups=[q]),{'groups':[g]})
    q['group_sha256']='bad'
    with pytest.raises(ValueError,match='provenance'):
        import_review({'samples':rs},envelope([review(r) for r in rs[:2]],groups=[q]),{'groups':[g]})


def test_unknown_group_cannot_mass_approve():
    rs,g,q=group_fixture('public-v7:unknown-source')
    with pytest.raises(ValueError,match='unknown source'):
        import_review({'samples':rs},envelope([review(r) for r in rs[:2]],groups=[q]),{'groups':[g]})


@pytest.mark.parametrize('semantic,corrections',[(True,0),(False,2)])
def test_bad_group_quarantines(semantic,corrections):
    rs,g,q=group_fixture();q['semantic_error']=semantic
    reviews=[review(r,agent='omen' if i<corrections else 'jett') for i,r in enumerate(rs[:2])]
    out=import_review({'samples':rs},envelope(reviews,groups=[q]),{'groups':[g]})
    assert all(not r['identity_eligible'] for r in out['samples'])


def alignment_fixture(tmp_path):
    from PIL import Image, ImageDraw
    path=tmp_path/'source.png'
    image=Image.new('RGB',(80,60),(35,35,35))
    ImageDraw.Draw(image).ellipse((30,20,50,40),outline='cyan',width=2)
    image.save(path)
    r=row(image_path=str(path),image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
          bbox_xyxy=[20,20,60,40],alignment=dict(policy_version='agent-identity-ring-align-1',
              source_coordinate_space='downloaded_image_pixels',accepted=False,human_confirmed=False,
              center_xy=None,diameter_px=None,rejection_reasons=['fixture_machine_failure'],geometry_verified=False))
    raw=image.crop(r['bbox_xyxy'])
    r['pixel_sha256']=hashlib.sha256(str(raw.size).encode()+raw.tobytes()).hexdigest()
    return image,r


def circle_confirmation(**kw):
    c=dict(center_xy=[40.,30.],diameter_px=20.,source_coordinate_space='downloaded_image_pixels',method='manual_pixel_circle')
    c.update(kw)
    return c


def test_manual_alignment_keeps_pending_identity_and_native_geometry_false(tmp_path):
    from src.vod_enrichment.agent_identity_geometry import render_aligned_crop
    image,r=alignment_fixture(tmp_path)
    item=review(r,decision='alignment_only',alignment_confirmation=circle_confirmation())
    result=import_review({'samples':[r]},envelope([item]))['samples'][0]
    assert result['review_state']=='pending' and not result['identity_eligible']
    assert result['alignment']['human_confirmed'] and not result['alignment']['accepted']
    assert not result['geometry_eligible'] and not result['alignment']['geometry_verified']
    assert not result['alignment']['native_geometry_known']
    assert result['alignment']['review_provenance']['original_machine_proposal']==r['alignment']
    crop=render_aligned_crop(image,result)
    assert crop.size==(128,128) and crop.mode=='RGB'
    assert result['alignment']['aligned_pixel_sha256']==hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest()
    assert 'human_confirmed' in result['alignment'] and not r['alignment']['human_confirmed']
    assert result['alignment']['confidence'] is None
    assert result['alignment']['rejection_reasons']==[]
    from src.vod_enrichment.agent_identity_train import load_crop
    assert load_crop(result).tobytes()==crop.tobytes()


def test_manual_circle_bounds_and_context_padding_are_distinct(tmp_path):
    _,r=alignment_fixture(tmp_path)
    item=review(r,decision='alignment_only',alignment_confirmation=circle_confirmation(center_xy=[10.,10.],diameter_px=20.))
    result=import_review({'samples':[r]},envelope([item]))['samples'][0]
    assert result['alignment']['human_confirmed']
    assert result['alignment']['truncated']
    assert result['alignment']['review_provenance']['source_image_size']==[80,60]


@pytest.mark.parametrize('changes',[{'center_xy':[float('nan'),30]},{'diameter_px':0},{'diameter_px':-1},
    {'center_xy':[0,0]},{'diameter_px':200},{'source_coordinate_space':'native_minimap'},
    {'geometry_verified':True}])
def test_manual_alignment_rejects_invalid_geometry_and_provenance(tmp_path,changes):
    _,r=alignment_fixture(tmp_path)
    with pytest.raises(ValueError):
        import_review({'samples':[r]},envelope([review(r,decision='alignment_only',alignment_confirmation=circle_confirmation(**changes))]))


def test_manual_alignment_rejects_modified_source_and_implicit_confirmation(tmp_path):
    _,r=alignment_fixture(tmp_path)
    with pytest.raises(ValueError,match='explicit circle'):
        import_review({'samples':[r]},envelope([review(r,decision='alignment_only')]))
    from pathlib import Path
    Path(r['image_path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash changed'):
        import_review({'samples':[r]},envelope([review(r,alignment_confirmation=circle_confirmation())]))


def test_alignment_review_uses_shared_render_raw_aspect_and_no_automatic_verification(tmp_path):
    from PIL import Image
    from src.vod_enrichment.agent_identity_geometry import render_aligned_crop
    image,r=alignment_fixture(tmp_path)
    r['alignment'].update(accepted=True,center_xy=[40,30],diameter_px=20,ellipse_axes_px=[20,20])
    out=tmp_path/'review'
    create_alignment_review({'samples':[r]},out,limit=1)
    snapshot=json.loads((out/'manifest.json').read_text())
    packet=json.loads((out/'packet.json').read_text())
    sample=packet['samples'][0]
    assert sample['protected_sha256']==protected_sha256(snapshot['samples'][0])
    assert sample['geometry_eligible'] is False and sample['alignment']['human_confirmed'] is False
    with Image.open(out/'media/a-raw.png') as raw:
        assert raw.size==(40,20)
    with Image.open(out/'media/a-aligned.png') as crop:
        assert crop.tobytes()==render_aligned_crop(image,snapshot['samples'][0]).tobytes()
    page=(out/'index.html').read_text(encoding='utf-8')
    assert 'canvas.width/rect.width' in page and 'manual_pixel_circle' in page
    assert 'geometry_verified=false' in page and '共享render' in page


@pytest.mark.parametrize('is_player,readability',[(False,'readable'),(True,'unreadable')])
def test_reviewed_negative_routes_reach_training_without_player_identity(tmp_path,is_player,readability):
    from src.vod_enrichment.agent_identity_train import MODEL_AGENTS, load_crop, targets
    _,r=alignment_fixture(tmp_path)
    r['crop_route']='alignment_pending'
    imported=import_review({'samples':[r]},envelope([review(r,is_player=is_player,readability=readability)]))['samples'][0]
    assert imported['crop_route']=='negative_raw_bbox'
    crop=load_crop(imported)
    assert crop.size==(128,128) and crop.mode=='RGB'
    identity, readable=targets(imported)
    if is_player is False:
        assert identity==len(MODEL_AGENTS)
    else:
        assert identity<0 and readable==0


def test_readable_player_review_cannot_fall_back_to_raw_identity(tmp_path):
    from src.vod_enrichment.agent_identity_train import load_crop, targets
    _,r=alignment_fixture(tmp_path)
    r['crop_route']='negative_raw_bbox'
    imported=import_review({'samples':[r]},envelope([review(r)]))['samples'][0]
    assert imported['crop_route']=='alignment_pending'
    assert all(value<0 for value in targets(imported))
    with pytest.raises(ValueError):
        load_crop(imported)
