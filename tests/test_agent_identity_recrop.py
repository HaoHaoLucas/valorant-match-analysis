import copy
import hashlib
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.vod_enrichment.agent_identity_recrop import (
    edge_candidates, frame_scale, propose_crop, native_crop, run, digest,
)
from src.vod_enrichment.agent_identity_bundle_loader import pixel_sha256


def scene():
    image=Image.new('RGB',(180,100),(25,25,25));draw=ImageDraw.Draw(image)
    centers=[(30,50),(90,50),(150,50)]
    for cx,cy in centers:
        draw.ellipse((cx-10,cy-12,cx+10,cy+12),fill=(80,90,100),outline=(230,230,230),width=2)
        draw.line((cx-2,cy-3,cx+3,cy+2),fill=(130,80,90),width=2)
    rgb=np.asarray(image)
    items=[dict(sample_id=str(i),center=c,old_side=36,flags=[],candidates=edge_candidates(rgb,c,36)) for i,c in enumerate(centers)]
    return rgb,items


def test_scale_from_pixels_not_loose_bbox_and_lossless_crop():
    rgb,items=scene();scale=frame_scale(items)
    assert scale['accepted'],scale
    p=propose_crop(rgb,items[0],items,scale)
    assert p['eligible'],p
    assert 25<=p['size_px']<=29 and p['size_px']<36  # retain the full 25px outer ring extent
    assert p['center_xy']==list(items[0]['center']) and not p['geometry_verified']
    crop=native_crop(rgb,p);l,t,r,b=p['source_box_xyxy']
    assert np.array_equal(crop,rgb[t:b,l:r])


def test_empty_blur_cannot_create_confident_edge():
    rgb=np.full((100,100,3),80,np.uint8)
    rows=[dict(sample_id=str(i),center=(20+30*i,50),old_side=28,flags=[],candidates=edge_candidates(rgb,(20+30*i,50),28)) for i in range(3)]
    scale=frame_scale(rows)
    assert not scale['accepted']
    assert not propose_crop(rgb,rows[0],rows,scale)['eligible']


@pytest.mark.parametrize('old_side,radius,expected',[(29,12.76400375366211,27),(31,13.630000114440918,29)])
def test_reported_expansion_examples_have_no_context_halo(old_side,radius,expected):
    rgb=np.zeros((100,100,3),np.uint8)
    edge=dict(axes_radius_px=[radius,radius],score=25.,coverage=1.,min_sector=10.)
    item=dict(center=(50.344,50.28),old_side=old_side,flags=[],candidates=[edge])
    p=propose_crop(rgb,item,[item],dict(accepted=True,axes_radius_px=edge['axes_radius_px']))
    assert p['eligible'] and p['size_px']==expected<old_side
    l,t,r,b=p['source_box_xyxy'];cx,cy=item['center']
    assert l<=cx-radius and r>=cx+radius and t<=cy-radius and b>=cy+radius


def test_compact_candidate_must_not_expand_or_silently_truncate():
    rgb,items=scene();scale=frame_scale(items)
    item=items[0];item['old_side']=20
    p=propose_crop(rgb,item,items,scale)
    assert not p['eligible'] and p['size_px']>20
    assert 'compact_crop_would_expand_old_box' in p['reasons']


def test_distinct_target_support_not_duplicate_votes():
    _,items=scene()
    clones=[copy.deepcopy(items[0]) for _ in range(4)]
    assert not frame_scale(clones)['accepted']


def test_neighbor_cannot_be_silently_cropped_as_target():
    rgb,items=scene();scale=frame_scale(items)
    neighbor=copy.deepcopy(items[0]);neighbor['center']=(42,50);neighbor['sample_id']='neighbor'
    p=propose_crop(rgb,items[0],[*items,neighbor],scale)
    assert not p['eligible'] and 'neighbor_disk_overlap' in p['reasons']


def test_center_risk_and_spike_are_quarantined_without_relabel():
    rgb,items=scene();scale=frame_scale(items)
    items[0]['flags']=['model_center_displaced_from_bbox']
    assert 'center_association_needs_review' in propose_crop(rgb,items[0],items,scale)['reasons']
    altered=rgb.copy();altered[46:54,27:34]=(255,255,0)
    assert 'yellow_portrait_overlay_candidate' in propose_crop(altered,items[0],items,scale)['reasons']


def test_peripheral_spike_is_not_allowed_by_clear_face_center():
    rgb,items=scene();scale=frame_scale(items)
    altered=rgb.copy();altered[46:54,20:26]=(230,250,15)
    p=propose_crop(altered,items[0],items,scale)
    assert not p['eligible'] and 'yellow_portrait_overlay_candidate' in p['reasons']
    altered[46:54,20:26]=(145,150,85)  # compressed/desaturated yellow-green edge
    assert 'yellow_portrait_overlay_candidate' in propose_crop(altered,items[0],items,scale)['reasons']


def test_excluded_neighbor_does_not_clear_old_risk():
    rgb,items=scene();scale=frame_scale(items)
    items[0]['flags']=['neighbor_portrait_region_may_overlap']
    p=propose_crop(rgb,items[0],items,scale)
    assert not p['eligible'] and 'existing_neighbor_risk' in p['reasons']


def test_source_boundary_no_padding():
    rgb,items=scene();p={'source_box_xyxy':[-1,0,19,20]}
    with pytest.raises(ValueError):native_crop(rgb,p)
    with pytest.raises(ValueError):edge_candidates(rgb,(-1,20),30)


@pytest.mark.parametrize('heldout',[False,True])
def test_bundle_preserves_identity_splits_pixels_and_snapshot(tmp_path,heldout):
    rgb,items=scene();source=tmp_path/'source.png';Image.fromarray(rgb).save(source)
    rows=[]
    for item in items:
        cx,cy=item['center'];old=tmp_path/(item['sample_id']+'.png')
        Image.fromarray(rgb[cy-18:cy+18,cx-18:cx+18]).save(old)
        rows.append(dict(sample_id=item['sample_id'],agent='sova',trust='public_weak',pool='weak_train',split='train',group_id='source',identity_mask=True,
            native_crop_path=old.name,native_crop_sha256=digest(old),provenance={'original_record':dict(image_path=str(source),image_sha256=digest(source),compact_crop=dict(center_xy=list(item['center']),flags=[]))}))
    human=dict(rows[0],sample_id='human',trust='human',pool='strong_train',agent=None,identity_mask=False)
    rows.append(human)
    all_rows=list(rows)
    if heldout:
        p=propose_crop(rgb,items[0],items,frame_scale(items))
        all_rows.append(dict(sample_id='reserved',pool='development',split='development',native_pixel_sha256=pixel_sha256(native_crop(rgb,p))))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'samples':all_rows}),encoding='utf-8')
    snapshot=tmp_path/'snapshot.json';snapshot.write_text(json.dumps(dict(manifest_sha256=digest(manifest),rows=[dict(sample_id=r['sample_id'],native_crop_sha256=r['native_crop_sha256']) for r in rows])),encoding='utf-8')
    before={p.name:digest(p) for p in tmp_path.glob('*.png')}
    report=run(manifest,snapshot,tmp_path/'out')
    output=json.loads((tmp_path/'out/manifest.json').read_text(encoding='utf-8'))['samples']
    assert {p.name:digest(p) for p in tmp_path.glob('*.png')}==before
    assert report['counts']['preserved']==1
    assert sum(r['recrop_status']=='candidate' for r in output)==(0 if heldout else 1)
    if heldout:assert report['quarantine_reasons']['new_pixel_overlap_with_heldout']==3
    assert all(r['split']=='train' for r in output)
    assert next(r for r in output if r['sample_id']=='human')['agent'] is None
    with pytest.raises(ValueError):run(manifest,snapshot,tmp_path/'out')
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Source hash'):run(manifest,snapshot,tmp_path/'tampered')
