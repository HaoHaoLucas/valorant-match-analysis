"""Observed-pixel ring alignment; neither a native circle nor a human label.

Public boxes are search ROIs only. Rendering uses one floating-point affine
sampling operation and never derives a center from the rectangle midpoint.
"""
from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

POLICY_VERSION = 'agent-identity-ring-align-1'
OUTPUT_SIZE = 128
CONTEXT_PER_SIDE = .15
PADDING_RGB = (127, 127, 127)


def _sample(array, xs, ys):
    return cv2.remap(array, np.asarray(xs,dtype=np.float32)[None,:],
                     np.asarray(ys,dtype=np.float32)[None,:],cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT,borderValue=0)[0]


def _support(rgb, cx, cy, radius):
    theta=np.linspace(0,2*np.pi,72,endpoint=False)
    direction=np.stack([np.cos(theta),np.sin(theta)],axis=-1)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    bands=[]
    for delta in (-.65,0,.65):
        xy=np.array([cx,cy])+direction*(radius+delta)
        bands.append(_sample(hsv,xy[:,0],xy[:,1]))
    bands=np.asarray(bands)
    # Per-angle strongest chromatic evidence, with a consistent dominant ring hue.
    idx=np.argmax(bands[:,:,1].astype(float)*bands[:,:,2],axis=0)
    ring=bands[idx,np.arange(len(theta))]
    chromatic=(ring[:,1]>80)&(ring[:,2]>65)
    histogram=np.bincount((ring[chromatic,0]//10).astype(int),minlength=18)
    if not histogram.any():
        return 0.,0.,0.,0.
    hue=float(np.argmax(histogram)*10+5)
    hue_delta=np.abs(ring[:,0].astype(float)-hue)
    consistent=chromatic&(np.minimum(hue_delta,180-hue_delta)<22)
    coverage=float(consistent.mean())
    outer=np.array([cx,cy])+direction*(radius+max(2.,radius*.22))
    inside=np.array([cx,cy])+direction*max(0,radius-max(2.,radius*.22))
    outside_hsv=_sample(hsv,outer[:,0],outer[:,1])
    inside_hsv=_sample(hsv,inside[:,0],inside[:,1])
    saturation_contrast=np.maximum(ring[:,1].astype(float)-outside_hsv[:,1],ring[:,1].astype(float)-inside_hsv[:,1])
    edge_support=float((consistent&(saturation_contrast>24)).mean())
    # Missing contiguous arcs cannot pass as a complete ring.
    sector=min(float(consistent[i:i+12].mean()) for i in range(0,72,12))
    score=.55*coverage+.30*edge_support+.15*sector
    return float(score),coverage,edge_support,sector


def propose_alignment(image, row):
    image=image.convert('RGB')
    width,height=image.size
    base=dict(policy_version=POLICY_VERSION,source_coordinate_space='downloaded_image_pixels',
              source_image_size=[width,height],center_xy=None,diameter_px=None,ellipse_axes_px=None,
              confidence=0.,accepted=False,human_confirmed=False,rejection_reasons=[],truncated=False,
              geometry_verified=False,native_geometry_known=False,training_geometry_eligible=False,
              shape='unresolved',context_per_side=CONTEXT_PER_SIDE,output_size=OUTPUT_SIZE,
              target_center_xy=[63.5,63.5],padding_rgb=list(PADDING_RGB),
              provenance='machine ring proposal; unknown download stretch is not inverted')
    box=row.get('bbox_xyxy')
    if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box):
        base['rejection_reasons']=['invalid_search_roi'];return base
    x1,y1,x2,y2=map(float,box)
    bw,bh=x2-x1,y2-y1
    if min(bw,bh)<5 or x2<=0 or y2<=0 or x1>=width or y1>=height:
        base['rejection_reasons']=['search_roi_too_small_or_outside'];return base
    margin=max(bw,bh)*.30
    left,top=max(0,math.floor(x1-margin)),max(0,math.floor(y1-margin))
    right,bottom=min(width,math.ceil(x2+margin)),min(height,math.ceil(y2+margin))
    rgb=np.array(image.crop((left,top,right,bottom)))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=np.uint8((hsv[:,:,1]>80)&(hsv[:,:,2]>65))*255
    contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    min_radius=max(2.5,min(bw,bh)*.25)
    max_radius=max(bw,bh)*.65
    proposals=[];ellipses=[]
    for contour in contours:
        if len(contour)<12:
            continue
        (cx,cy),(a,b),angle=cv2.fitEllipse(contour)
        small,big=sorted((a,b))
        if small<=0 or not min_radius<=small/2<=max_radius or big/2>max_radius*1.3:
            continue
        if not x1-1<=cx+left<=x2+1 or not y1-1<=cy+top<=y2+1:
            continue
        ellipse=dict(center_xy=[cx+left,cy+top],axes_px=[a,b],angle_degrees=angle,axis_ratio=big/small)
        ellipses.append(ellipse)
        if big/small<1.25:
            proposals.append((cx,cy,(a+b)/4))
    circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,dp=1,minDist=max(3,min_radius),
                             param1=60,param2=9,minRadius=max(2,int(min_radius)),maxRadius=max(3,int(max_radius)))
    if circles is not None:
        proposals.extend(tuple(map(float,c)) for c in circles[0])
    candidates=[]
    for cx,cy,radius in proposals:
        if not x1-1<=cx+left<=x2+1 or not y1-1<=cy+top<=y2+1:
            continue
        # Search a narrow subpixel radius neighborhood, not an arbitrary tiny ring.
        scored=[(*_support(rgb,cx,cy,radius+dr),radius+dr) for dr in (-.7,0,.7) if radius+dr>=min_radius]
        if not scored: continue
        score,coverage,edge,sector,radius=max(scored)
        candidates.append(dict(center_xy=[float(cx+left),float(cy+top)],diameter_px=float(radius*2),
                               score=score,coverage=coverage,edge_support=edge,min_sector_support=sector))
    candidates.sort(key=lambda c:c['score'],reverse=True)
    # Collapse inner/outer edges of the same ring; retain distinct overlapping centers.
    distinct=[]
    for c in candidates:
        if any(np.linalg.norm(np.array(c['center_xy'])-p['center_xy'])<min(c['diameter_px'],p['diameter_px'])*.25 for p in distinct):
            continue
        distinct.append(c)
    base['candidates']=distinct[:8]
    base['ellipse_candidates']=ellipses[:8]
    if not distinct:
        base['rejection_reasons']=['no_supported_ring']
        base['truncated']=bool(x1<=0 or y1<=0 or x2>=width or y2>=height)
        if base['truncated']:base['rejection_reasons'].append('source_boundary_truncation')
        if any(e['axis_ratio']>=1.25 for e in ellipses):base['rejection_reasons'].append('noncircular_or_stretched')
        return base
    best=distinct[0];cx,cy=best['center_xy'];radius=best['diameter_px']/2
    base.update(center_xy=best['center_xy'],diameter_px=best['diameter_px'],confidence=best['score'],
                ellipse_axes_px=[best['diameter_px'],best['diameter_px']],shape='apparent_circle_in_source_pixels',
                support=dict(coverage=best['coverage'],edge_support=best['edge_support'],min_sector=best['min_sector_support']))
    reasons=[]
    # Identity association gate: a small ring near an ROI edge is often a
    # neighbouring marker. The rectangle only rejects ambiguity; its center
    # never substitutes for the fitted center.
    box_center=np.array([(x1+x2)/2,(y1+y2)/2])
    association_offset=float(np.linalg.norm(np.array([cx,cy])-box_center))
    base['identity_association']=dict(offset_from_roi_center_px=association_offset,
                                      diameter_to_short_roi_ratio=best['diameter_px']/min(bw,bh))
    if best['diameter_px']<min(bw,bh)*.70:
        reasons.append('undersized_ring_may_be_internal_or_neighbour_marker')
    if association_offset>min(bw,bh)*.30:
        reasons.append('ring_target_association_ambiguous')
    if best['score']<.73 or best['coverage']<.78 or best['edge_support']<.45 or best['min_sector_support']<.5:
        reasons.append('low_or_incomplete_ring_support')
    if len(distinct)>1 and distinct[1]['score']>=max(.65,best['score']*.80):
        reasons.append('multiple_ring_identity_ambiguity')
    if any(e['axis_ratio']>=1.25 and np.linalg.norm(np.array(e['center_xy'])-[cx,cy])<radius*.5 for e in ellipses):
        reasons.append('noncircular_or_stretched')
    span=best['diameter_px']*(1+2*CONTEXT_PER_SIDE)
    truncated=cx-span/2<0 or cy-span/2<0 or cx+span/2>width-1 or cy+span/2>height-1
    base['truncated']=bool(truncated)
    if truncated:reasons.append('source_boundary_truncation')
    base.update(accepted=not reasons,rejection_reasons=reasons)
    return base


def render_aligned_crop(image, row):
    a=row.get('alignment',{})
    if a.get('policy_version')!=POLICY_VERSION or not (a.get('accepted') is True or a.get('human_confirmed') is True):
        raise ValueError('accepted machine alignment or explicit human confirmation required')
    if a.get('source_coordinate_space')!='downloaded_image_pixels':
        raise ValueError('unsupported alignment coordinate space')
    center=a.get('center_xy');d=a.get('diameter_px')
    if not isinstance(center,(list,tuple)) or len(center)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in center) or not isinstance(d,(int,float)) or not math.isfinite(d) or d<=0:
        raise ValueError('finite center and positive diameter required')
    span=d*(1+2*CONTEXT_PER_SIDE)
    grid=(np.arange(OUTPUT_SIZE,dtype=np.float32)-(OUTPUT_SIZE-1)/2)*(span/OUTPUT_SIZE)
    xs,ys=np.meshgrid(grid+center[0],grid+center[1])
    rgb=np.asarray(image.convert('RGB'))
    result=cv2.remap(rgb,xs,ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=PADDING_RGB)
    return Image.fromarray(result,'RGB')


def run_alignment_batch(manifest_path, packet_path, out):
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'examples').mkdir()
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    packet=json.loads(Path(packet_path).read_text(encoding='utf-8'))
    ids={r['sample_id'] for r in packet['samples']}
    selected=[r for r in manifest['samples'] if r['sample_id'] in ids]
    counts=Counter();sources={};offsets=[];diameters=[];examples=[];cached_path=None;image=None
    # Deterministic source and outcome diversity, up to three examples per pair.
    example_counts=Counter()
    for r in selected:
        if r['image_path']!=cached_path:
            with Image.open(r['image_path']) as opened:image=opened.convert('RGB')
            cached_path=r['image_path']
        a=propose_alignment(image,r);r['alignment']=a;r['crop_route']='aligned_player' if a['accepted'] else 'alignment_pending'
        outcome='accepted' if a['accepted'] else 'rejected';counts[outcome]+=1
        for reason in a['rejection_reasons']:counts[reason]+=1
        sources.setdefault(r['source_id'],Counter())[outcome]+=1
        if a['center_xy']:
            bx=(r['bbox_xyxy'][0]+r['bbox_xyxy'][2])/2;by=(r['bbox_xyxy'][1]+r['bbox_xyxy'][3])/2
            offsets.append(float(math.hypot(a['center_xy'][0]-bx,a['center_xy'][1]-by)));diameters.append(a['diameter_px'])
        key=(r['source_id'],outcome)
        if example_counts[key]<3:
            example_counts[key]+=1
            canvas=image.copy();draw=ImageDraw.Draw(canvas);draw.rectangle(r['bbox_xyxy'],outline='red',width=2)
            if a['center_xy']:
                cx,cy=a['center_xy'];rad=a['diameter_px']/2;draw.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),outline='lime',width=1)
            canvas.thumbnail((640,640));canvas.save(out/'examples'/f"{r['sample_id']}-context.jpg")
            image.crop(r['bbox_xyxy']).resize((128,128)).save(out/'examples'/f"{r['sample_id']}-before.png")
            if a['accepted']:render_aligned_crop(image,r).save(out/'examples'/f"{r['sample_id']}-aligned.png")
            examples.append(dict(sample_id=r['sample_id'],source_id=r['source_id'],outcome=outcome,alignment=a))
    def distribution(values):
        return dict(zip(('min','p25','median','p75','max'),map(float,np.percentile(values,[0,25,50,75,100])))) if values else None
    report=dict(policy_version=POLICY_VERSION,scope='all review-packet representatives only, not all public boxes',sample_count=len(selected),
                counts=dict(counts),source_counts={k:dict(v) for k,v in sources.items()},diameter_px=distribution(diameters),
                center_offset_from_box_center_px=distribution(offsets),elapsed_seconds=time.perf_counter()-start,
                geometry_verified_count=0,human_labels_created=0,accuracy_vs_truth=None,
                limitation='diagnostic machine proposals only; no ground-truth accuracy or native circle restoration',examples=examples)
    snapshot=dict(version=manifest['version'],parent_manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
                  scope='review representatives',samples=selected)
    for name,obj in [('manifest.json',snapshot),('metrics.json',report)]:
        with (out/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--packet',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();report=run_alignment_batch(args.manifest,args.packet,args.out)
    print(json.dumps({k:report[k] for k in ('sample_count','counts','elapsed_seconds')}))
