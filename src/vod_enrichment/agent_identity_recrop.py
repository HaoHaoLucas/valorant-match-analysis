"""Native-pixel recrop candidates from anchored edges and same-frame scale agreement.

The original bbox limits the search; it never directly sets the output size.
Centers, identities, splits and source pixels are immutable. Machine proposals
remain weak geometry evidence; ambiguous targets are quarantined, not relabeled.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .agent_identity_bundle_loader import compact_square_rgb128_v1, pixel_sha256

POLICY = dict(version='anchored-edge-recrop-3', min_edge_score=12., min_coverage=.80,
              min_sector=5., scale_tolerance=.16, min_scale_support=3,
              context_multiplier=1., context_pixels=0., rounding_allowance_px=1., min_side=14,
              max_center_rounding_px=.5, human_confirmed=False)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def edge_candidates(rgb, center, old_side):
    """Score balanced radial gradients on axis-aligned apparent ellipses.

    Downloaded-image stretch is preserved. Interpolation only measures edges;
    materialized native crops are exact integer source slices.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('uint8 RGB source required')
    if len(center) != 2 or not all(math.isfinite(x) for x in (*center, old_side)) or old_side < 8:
        raise ValueError('Finite pinned center and positive search span required')
    if not 0 <= center[0] < rgb.shape[1] or not 0 <= center[1] < rgb.shape[0]:
        raise ValueError('Center outside source image')
    cx, cy = center
    extent=math.ceil(old_side*.8+4)
    l,t=max(0,math.floor(cx)-extent),max(0,math.floor(cy)-extent)
    local=rgb[t:min(rgb.shape[0],math.floor(cy)+extent+1),l:min(rgb.shape[1],math.floor(cx)+extent+1)]
    cx-=l;cy-=t
    gray=cv2.GaussianBlur(cv2.cvtColor(local,cv2.COLOR_RGB2GRAY).astype(np.float32),(3,3),.6)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8
    axes=np.array([(r*math.sqrt(q),r/math.sqrt(q)) for q in (.7,.8,.9,1.,1.1,1.2,1.3,1.4)
                   for r in np.arange(max(4,old_side*.23),old_side*.53,.5)],dtype=np.float32)
    theta=np.linspace(0,2*np.pi,96,endpoint=False,dtype=np.float32)[None,:]
    rx,ry=axes[:,0,None],axes[:,1,None]
    nx,ny=np.cos(theta)/rx,np.sin(theta)/ry
    n=np.hypot(nx,ny);nx=nx/n;ny=ny/n
    xs,ys=cx+rx*np.cos(theta),cy+ry*np.sin(theta)
    edge=np.zeros(xs.shape,np.float32)
    for delta in (-.7,0,.7):
        x,y=(xs+nx*delta).astype(np.float32),(ys+ny*delta).astype(np.float32)
        samplex=cv2.remap(gx,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        sampley=cv2.remap(gy,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        edge=np.maximum(edge,np.abs(samplex*nx+sampley*ny))
    sectors=np.minimum(edge,35).reshape(-1,8,12).mean(2)
    scores=np.sort(sectors,axis=1)[:,:6].mean(1)
    # Clipping protects against isolated strong edges, but saturated ties must
    # not pick the smallest radius merely because it appears first in the grid.
    raw_scores=np.sort(edge.reshape(-1,8,12).mean(2),axis=1)[:,:6].mean(1)
    coverage=(edge>6).mean(1)
    order=np.lexsort((-raw_scores,-scores))
    # Keep distinct radius/shape alternatives, not 20 copies of the same peak.
    result=[]
    for i in order:
        a=axes[i]
        if any(max(abs(a[j]/p['axes_radius_px'][j]-1) for j in (0,1))<.09 for p in result):
            continue
        result.append(dict(axes_radius_px=list(map(float,a)),score=float(scores[i]),raw_score=float(raw_scores[i]),
                           coverage=float(coverage[i]),min_sector=float(sectors[i].min())))
        if len(result)==12:break
    return result


def relative_axes(a,b):
    return max(abs(x/y-1) for x,y in zip(a,b))


def supported(p):
    return (p['score']>=POLICY['min_edge_score'] and p['coverage']>=POLICY['min_coverage']
            and p['min_sector']>=POLICY['min_sector'])


def frame_scale(items):
    """One vote per distinct isolated target; cannot bootstrap from neighboring faces."""
    seeds=[]
    for item in items:
        if not item['candidates'] or not supported(item['candidates'][0]):continue
        if any(f in item['flags'] for f in ('model_center_displaced_from_bbox','visual_overlay_occlusion')):continue
        best=item['candidates'][0];r=max(best['axes_radius_px'])
        if any(other is not item and math.dist(item['center'],other['center'])<r+max(other['candidates'][0]['axes_radius_px'])+1
               for other in items if other['candidates']):continue
        seeds.append(item)
    clusters=[]
    for item in seeds:
        axes=item['candidates'][0]['axes_radius_px']
        votes=[s for s in seeds if relative_axes(s['candidates'][0]['axes_radius_px'],axes)<=POLICY['scale_tolerance']]
        clusters.append(votes)
    if not clusters:return dict(accepted=False,reason='no_isolated_scale_support',support_ids=[])
    votes=max(clusters,key=lambda v:(len(v),sum(s['candidates'][0]['score'] for s in v)))
    ids={s['sample_id'] for s in votes}
    distinct_centers={tuple(s['center']) for s in votes}
    if len(distinct_centers)<POLICY['min_scale_support'] or len(votes)<math.ceil(len(seeds)*.6):
        return dict(accepted=False,reason='insufficient_or_conflicting_frame_scale',support_ids=sorted(ids))
    axes=np.median([s['candidates'][0]['axes_radius_px'] for s in votes],axis=0).tolist()
    return dict(accepted=True,axes_radius_px=axes,support_ids=sorted(ids),isolated_targets=len(seeds))


def yellow_overlap_fraction(rgb, center, axes):
    cx,cy=center;rx,ry=axes
    l,t=max(0,math.floor(cx-rx*1.15)),max(0,math.floor(cy-ry*1.15))
    r,b=min(rgb.shape[1],math.ceil(cx+rx*1.15)+1),min(rgb.shape[0],math.ceil(cy+ry*1.15)+1)
    yy,xx=np.mgrid[t:b,l:r]
    core=((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1.15**2
    hsv=cv2.cvtColor(rgb[t:b,l:r],cv2.COLOR_RGB2HSV)
    # Broadcast compression can desaturate the yellow icon and darken its edge.
    yellow=(hsv[:,:,0]>=25)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>=105)&(hsv[:,:,2]>=90)&core
    return float(yellow.sum()/max(1,core.sum())),int(yellow.sum())


def propose_crop(rgb, item, items, scale):
    reasons=[];choices=item['candidates']
    if not choices:return dict(eligible=False,reasons=['no_edge_candidate'])
    if not scale['accepted']:
        # Single isolated circles are not enough to certify the target vs an inner face edge.
        reasons.append(scale['reason']);best=choices[0]
    else:
        matching=[p for p in choices if relative_axes(p['axes_radius_px'],scale['axes_radius_px'])<=POLICY['scale_tolerance']]
        if not matching:reasons.append('target_disagrees_with_frame_scale');best=choices[0]
        else:best=max(matching,key=lambda p:(p['score'],p.get('raw_score',0.)))
    axes=best['axes_radius_px'];r=max(axes);cx,cy=item['center']
    if not supported(best):reasons.append('incomplete_or_weak_boundary')
    if 'model_center_displaced_from_bbox' in item['flags']:reasons.append('center_association_needs_review')
    if 'visual_overlay_occlusion' in item['flags']:reasons.append('existing_overlay_risk')
    # Other labels may have been excluded from this training snapshot. Absence
    # from the selected items cannot clear a previously detected neighbor risk.
    if 'neighbor_portrait_region_may_overlap' in item['flags']:reasons.append('existing_neighbor_risk')
    if any(other is not item and math.dist(item['center'],other['center'])<r+max(other['candidates'][0]['axes_radius_px'])+1
           for other in items if other['candidates']):reasons.append('neighbor_disk_overlap')
    yellow,count=yellow_overlap_fraction(rgb,item['center'],axes)
    if yellow>.025 and count>=6:reasons.append('yellow_portrait_overlay_candidate')
    # No contextual halo. One pixel covers at most half a pixel of integer
    # center rounding per side, so the measured ellipse remains enclosed.
    side=math.ceil(2*r+POLICY['rounding_allowance_px'])
    if side<POLICY['min_side']:reasons.append('insufficient_native_extent')
    # Do not silently clamp: that could truncate the measured target. Enlargement
    # is a geometry conflict for human inspection, never a compact candidate.
    if side>item['old_side']:reasons.append('compact_crop_would_expand_old_box')
    if side<item['old_side']*.55:reasons.append('large_scale_change_needs_review')
    l,t=math.floor(cx-side/2+.5),math.floor(cy-side/2+.5)
    bounds=[l,t,l+side,t+side]
    if l<0 or t<0 or l+side>rgb.shape[1] or t+side>rgb.shape[0]:reasons.append('source_boundary')
    return dict(eligible=not reasons,reasons=sorted(set(reasons)),center_xy=list(item['center']),
                axes_radius_px=axes,source_box_xyxy=bounds,size_px=side,
                score=best['score'],coverage=best['coverage'],min_sector=best['min_sector'],
                yellow_portrait_fraction=yellow,frame_scale=scale,
                resampling='none',coordinate_space='downloaded_source_pixels_not_native_video',
                human_confirmed=False,geometry_verified=False,method=POLICY['version'])


def native_crop(rgb, proposal):
    l,t,r,b=proposal['source_box_xyxy']
    if min(l,t)<0 or r>rgb.shape[1] or b>rgb.shape[0] or r-l!=b-t or r<=l:
        raise ValueError('Cannot materialize padded/truncated crop')
    return Image.fromarray(rgb[t:b,l:r].copy())


def gallery(out, records):
    cards=[]
    for r in records:
        cards.append(dict(sample_id=r['sample_id'],agent=r.get('agent'),status=r['recrop_status'],
            before=Path(r['old_native_path']).as_uri() if r.get('old_native_path') else None,
            after=r.get('candidate_native_path'),old_side=r.get('old_side'),
            side=r.get('geometry',{}).get('size_px'),reasons=r.get('geometry',{}).get('reasons',[])))
    page='''<!doctype html><meta charset="utf-8"><title>头像边界重裁</title>
<style>body{background:#171b22;color:#eee;font:16px Arial;padding:24px}header{position:sticky;top:0;background:#171b22;padding:10px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}article{background:#252b35;padding:16px;overflow-wrap:anywhere}img{width:128px;height:128px;image-rendering:pixelated}figure{display:inline-block;margin:8px}select,button{font:inherit;padding:6px}small{display:block}</style>
<h1>固定圆心，按图像边界与同帧尺度重裁</h1><p>左侧旧图，右侧新候选。机器几何候选，不改身份标签；原生裁剪没有缩放。隔离样本不会进入新的身份训练候选。</p>
<header><select id="status"><option value="candidate">可用弱监督候选</option><option value="quarantined">隔离待处理</option><option value="preserved">保留原样</option><option value="">全部</option></select><select id="agent"><option value="">全部特工</option></select><button id="prev">上一页</button><span id="count"></span><button id="next">下一页</button></header><main></main>
<script id="data" type="application/json">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);let page=0;
for(const a of [...new Set(rows.map(r=>r.agent).filter(Boolean))].sort()){const o=document.createElement('option');o.value=o.textContent=a;$('agent').append(o)}
function render(){const rr=rows.filter(r=>(!$('status').value||r.status===$('status').value)&&(!$('agent').value||r.agent===$('agent').value));page=Math.max(0,Math.min(page,Math.ceil(rr.length/18)-1));document.querySelector('main').replaceChildren();for(const r of rr.slice(page*18,page*18+18)){const a=document.createElement('article'),h=document.createElement('b');h.textContent=r.agent+' · '+r.status;a.append(h);for(const [src,label] of [[r.before,'旧 '+r.old_side+'px'],[r.after,'候选 '+r.side+'px']])if(src){const f=document.createElement('figure'),im=new Image(),c=document.createElement('figcaption');im.src=src;c.textContent=label;f.append(im,c);a.append(f)}const s=document.createElement('small');s.textContent=r.sample_id+' / '+r.reasons.join(', ');a.append(s);document.querySelector('main').append(a)}$('count').textContent=rr.length+' 张 / '+(page+1)+' 页';}
$('status').onchange=$('agent').onchange=()=>{page=0;render()};$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};render();</script>'''
    (out/'review.html').write_text(page.replace('__DATA__',json.dumps(cards,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')


def run(manifest_path, snapshot_path, out):
    manifest_path,snapshot_path,out=map(lambda p:Path(p).resolve(),(manifest_path,snapshot_path,out))
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh empty output directory')
    parent=read(manifest_path);snapshot=read(snapshot_path)
    if digest(manifest_path)!=snapshot['manifest_sha256']:raise ValueError('Training snapshot manifest mismatch')
    rows={r['sample_id']:r for r in parent['samples']}
    chosen=[rows[s['sample_id']] for s in snapshot['rows']]
    for s,r in zip(snapshot['rows'],chosen):
        if s['native_crop_sha256']!=r['native_crop_sha256']:raise ValueError('Snapshot native crop mismatch')
    out.mkdir(parents=True,exist_ok=True);(out/'native').mkdir();(out/'rgb128').mkdir()
    groups=defaultdict(list);records=[];hashes={str(manifest_path):digest(manifest_path),str(snapshot_path):digest(snapshot_path)}
    for r in chosen:
        p=manifest_path.parent/r['native_crop_path']
        if digest(p)!=r['native_crop_sha256']:raise ValueError('Old native pixels changed')
        base=dict(sample_id=r['sample_id'],agent=r.get('agent'),trust=r['trust'],pool=r['pool'],
                  split=r.get('split'),group_id=r.get('group_id'),identity_mask=r.get('identity_mask'),
                  readability_mask=r.get('readability_mask'),readability=r.get('readability'),
                  old_native_path=str(p),old_native_sha256=r['native_crop_sha256'])
        with Image.open(p) as im:
            base['old_side']=im.width
            base['old_native_pixel_sha256']=pixel_sha256(im)
        if r['trust']!='public_weak':
            base.update(recrop_status='preserved',identity_training_eligible=bool(r.get('identity_mask')),
                        preservation_reason='existing_human_or_new_source_geometry_not_replaced')
            records.append(base);continue
        orig=r['provenance']['original_record'];crop=orig['compact_crop']
        base.update(source_path=orig['image_path'],source_sha256=orig['image_sha256'],
                    center=crop['center_xy'],flags=crop.get('flags',[]),parent_record=r)
        groups[orig['image_path']].append(base)
    for gi,(source,items) in enumerate(sorted(groups.items())):
        source=Path(source)
        hashes[str(source)]=digest(source)
        if any(hashes[str(source)]!=r['source_sha256'] for r in items):raise ValueError('Source hash mismatch')
        with Image.open(source) as im:rgb=np.asarray(im.convert('RGB'))
        for item in items:item['candidates']=edge_candidates(rgb,item['center'],item['old_side'])
        scale=frame_scale(items)
        proposals=[propose_crop(rgb,item,items,scale) for item in items]
        for item,proposal in zip(items,proposals):
            item.update(geometry=proposal,recrop_status='candidate' if proposal['eligible'] else 'quarantined',
                        identity_training_eligible=proposal['eligible'] and bool(item['identity_mask']),
                        label_trust_unchanged=True,human_confirmed=False)
            if 'source_boundary' not in proposal['reasons']:
                native=native_crop(rgb,proposal);name=hashlib.sha256(item['sample_id'].encode()).hexdigest()[:24]+'.png'
                npth=out/'native'/name;spth=out/'rgb128'/name
                native.save(npth);compact_square_rgb128_v1(native).save(spth)
                with Image.open(npth) as saved:
                    if saved.size!=native.size or saved.tobytes()!=native.tobytes():raise ValueError('Lossless crop verification failed')
                item.update(candidate_native_path=npth.relative_to(out).as_posix(),candidate_native_sha256=digest(npth),
                            candidate_native_pixel_sha256=pixel_sha256(native),candidate_rgb128_path=spth.relative_to(out).as_posix(),
                            candidate_rgb128_sha256=digest(spth))
            for key in ('parent_record','candidates','center','flags'):item.pop(key,None)
            records.append(item)
        if (gi+1)%100==0:print(json.dumps(dict(source_images=gi+1,total_images=len(groups))),flush=True)
    # Recropping can create new identical pixels. Conflicts and aliases must not reenter training.
    pixels=defaultdict(list)
    heldout_pixels=set()
    for r in parent['samples']:
        if r.get('pool')=='development' or r.get('split') in ('development','validation','independent_test'):
            heldout_pixels.update(r[k] for k in ('native_pixel_sha256','pixel_sha256') if r.get(k))
    for r in records:
        if r.get('candidate_native_pixel_sha256'):
            pixels[r['candidate_native_pixel_sha256']].append(r)
            with Image.open(out/r['candidate_rgb128_path']) as im:standard_hash=pixel_sha256(im)
            if r['candidate_native_pixel_sha256'] in heldout_pixels or standard_hash in heldout_pixels:
                r.update(recrop_status='quarantined',identity_training_eligible=False)
                r['geometry']['reasons'].append('new_pixel_overlap_with_heldout')
        elif r['recrop_status']=='preserved':pixels[r['old_native_pixel_sha256']].append(r)
    for bucket in pixels.values():
        if len({r['agent'] for r in bucket})>1:
            for r in bucket:
                if r['recrop_status']=='preserved':continue
                r.update(recrop_status='quarantined',identity_training_eligible=False)
                r['geometry']['reasons'].append('new_pixel_label_conflict')
        else:
            eligible=sorted((r for r in bucket if r['recrop_status']=='candidate'),key=lambda r:r['sample_id'])
            preserved=[r for r in bucket if r['recrop_status']=='preserved']
            leader=preserved[0] if preserved else (eligible[0] if eligible else None)
            for r in (eligible if preserved else eligible[1:]):
                r.update(recrop_status='quarantined',identity_training_eligible=False,duplicate_of=leader['sample_id'])
                r['geometry']['reasons'].append('new_pixel_duplicate')
    records.sort(key=lambda r:r['sample_id'])
    for path,expected in hashes.items():
        if digest(path)!=expected:raise ValueError('Input changed during recrop')
    for r in records:
        if digest(r['old_native_path'])!=r['old_native_sha256']:raise ValueError('Old crop changed during recrop')
    write(out/'manifest.json',dict(version=POLICY['version'],policy=POLICY,parent_manifest_path=str(manifest_path),
        parent_manifest_sha256=hashes[str(manifest_path)],snapshot_sha256=hashes[str(snapshot_path)],samples=records,
        use='explicit alternate training candidates; original bundle and development records unchanged',
        human_labels_created=0,training_performed=False,default_changed=False))
    counts=Counter(r['recrop_status'] for r in records)
    reasons=Counter(reason for r in records for reason in r.get('geometry',{}).get('reasons',[]))
    eligible=[r for r in records if r['recrop_status']=='candidate']
    report=dict(counts=dict(counts),quarantine_reasons=dict(reasons),source_images=len(groups),
                candidates_shrunk=sum(r['geometry']['size_px']<r['old_side'] for r in eligible),
                candidate_old_median=float(np.median([r['old_side'] for r in eligible])) if eligible else None,
                candidate_new_median=float(np.median([r['geometry']['size_px'] for r in eligible])) if eligible else None,
                per_agent={str(a):dict(Counter(r['recrop_status'] for r in records if r['agent']==a)) for a in sorted({r['agent'] for r in records},key=str)},
                source_code_sha256=digest(__file__),manifest_sha256=digest(out/'manifest.json'),input_hashes=hashes,
                source_pixels_verified=True,identity_labels_changed=0,split_changed=False,
                accuracy_accepted=False,training_performed=False,default_changed=False)
    write(out/'report.json',report);gallery(out,records)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','snapshot','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=run(a.manifest,a.snapshot,a.out)
    print(json.dumps({k:r[k] for k in ('counts','quarantine_reasons','candidates_shrunk','candidate_old_median','candidate_new_median')}))


if __name__=='__main__':main()
