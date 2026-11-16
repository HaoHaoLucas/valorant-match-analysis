import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.vod_enrichment.agent_identity_geometry import (
    POLICY_VERSION, propose_alignment, render_aligned_crop,
)


def fixture(center=(50,50),radius=12,box=None,arrow=False):
    im=Image.new('RGB',(100,100),(25,25,25));draw=ImageDraw.Draw(im)
    cx,cy=center
    draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),outline=(20,220,250),width=2)
    if arrow:draw.polygon([(cx-3,cy-radius),(cx+3,cy-radius),(cx,cy-radius-8)],fill=(20,220,250))
    return im,dict(bbox_xyxy=box or [cx-radius-2,cy-radius-2,cx+radius+2,cy+radius+2])


@pytest.mark.parametrize('radius',[7,12,20])
def test_scale_and_center(radius):
    im,r=fixture(radius=radius);a=propose_alignment(im,r)
    assert a['accepted'],a
    assert math.dist(a['center_xy'],[50,50])<=1
    assert abs(a['diameter_px']-radius*2)<=2
    assert a['geometry_verified'] is False and a['native_geometry_known'] is False


def test_offset_box_and_arrow_do_not_define_center():
    im,r=fixture(box=[34,29,66,65],arrow=True);a=propose_alignment(im,r)
    assert a['center_xy'] is not None
    assert math.dist(a['center_xy'],[50,50])<2
    assert a['center_xy'][1]>(r['bbox_xyxy'][1]+r['bbox_xyxy'][3])/2


def test_ellipse_is_not_native_circle():
    im=Image.new('RGB',(100,100),(25,25,25));ImageDraw.Draw(im).ellipse([25,38,75,62],outline=(20,220,250),width=2)
    a=propose_alignment(im,{'bbox_xyxy':[23,36,77,64]})
    assert not a['accepted'] and not a['native_geometry_known']


def test_overlapping_multiple_rings_reject():
    im=Image.new('RGB',(100,100),(25,25,25));draw=ImageDraw.Draw(im)
    for x in (40,60):draw.ellipse([x-12,38,x+12,62],outline=(20,220,250),width=2)
    a=propose_alignment(im,{'bbox_xyxy':[25,35,75,65]})
    assert not a['accepted'],a


def test_no_ring_and_boundary_fail_closed():
    a=propose_alignment(Image.new('RGB',(80,80),'gray'),{'bbox_xyxy':[20,20,50,50]})
    assert not a['accepted'] and a['rejection_reasons']
    im,r=fixture(center=(4,50));a=propose_alignment(im,{'bbox_xyxy':[0,36,20,64]})
    assert not a['accepted']


def alignment(center=(50,50),d=24):
    return dict(policy_version=POLICY_VERSION,source_coordinate_space='downloaded_image_pixels',center_xy=list(center),diameter_px=d,accepted=True)


def test_affine_center_context_and_no_integer_crop_drift():
    # Linear image gives exact subpixel spatial coordinates away from image edges.
    yy,xx=np.mgrid[:100,:100];im=Image.fromarray(np.stack((xx*2,yy*2,xx*0+70),axis=-1).astype('uint8'))
    out=np.asarray(render_aligned_crop(im,{'alignment':alignment((50.25,49.75))}))
    assert out.shape==(128,128,3)
    assert abs(float(out[63:65,63:65,0].mean())-100.5)<1
    assert abs(float(out[63:65,63:65,1].mean())-99.5)<1
    # 15% on each side means source circle occupies 128/1.3, not bbox width.
    expected_span=24*1.3
    assert abs(float(out[64,-1,0])-2*(50.25+63.5*expected_span/128))<1


def test_padding_and_invalid_geometry():
    out=np.asarray(render_aligned_crop(Image.new('RGB',(40,40),'black'),{'alignment':alignment((1,1),20)}))
    assert (out[0,0]==127).all()
    a=alignment();a['accepted']=False
    with pytest.raises(ValueError):render_aligned_crop(Image.new('RGB',(40,40)),{'alignment':a})
    a['human_confirmed']=True
    assert render_aligned_crop(Image.new('RGB',(40,40)),{'alignment':a}).size==(128,128)
    a['diameter_px']=float('nan')
    with pytest.raises(ValueError):render_aligned_crop(Image.new('RGB',(40,40)),{'alignment':a})


def test_small_neighbour_ring_does_not_become_target():
    im=Image.new('RGB',(100,100),(25,25,25))
    ImageDraw.Draw(im).ellipse([56,56,70,70],outline=(20,220,250),width=2)
    a=propose_alignment(im,{'bbox_xyxy':[30,30,70,70]})
    assert not a['accepted']
    assert a['rejection_reasons']
