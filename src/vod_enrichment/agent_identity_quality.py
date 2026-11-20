"""Reversible central-detail screening of immutable avatar recrop candidates.

Image metrics propose quality exclusions; they do not establish readability,
identity correctness or model accuracy. Existing geometry exclusions persist.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .agent_identity_recrop import digest, read, write


POLICY = dict(version='avatar-central-detail-1', measurement_side=32,
              core_radius=10., severe_detail=3.5, severe_laplacian=90.,
              review_detail=5., low_contrast=15., small_native_side=16,
              semantic_readability_verified=False)


def measure(image):
    """Measure only central detail; resizing here never changes training pixels."""
    if image.mode != 'RGB' or image.width != image.height or image.width < 3:
        raise ValueError('Expected native RGB square of at least 3 pixels')
    gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY).astype(np.float32)
    side=POLICY['measurement_side']
    g=cv2.resize(gray,(side,side),interpolation=cv2.INTER_AREA if image.width>side else cv2.INTER_LINEAR)
    yy,xx=np.mgrid[:side,:side]
    core=(xx-(side-1)/2)**2+(yy-(side-1)/2)**2<=POLICY['core_radius']**2
    lap=cv2.Laplacian(g,cv2.CV_32F)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)/8
    gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)/8
    detail=g-cv2.GaussianBlur(g,(0,0),1.)
    return dict(native_side=image.width,central_laplacian=float(lap[core].var()),
                central_gradient=float(np.sqrt((gx[core]**2+gy[core]**2).mean())),
                central_contrast=float(g[core].std()),
                central_detail=float(np.sqrt((detail[core]**2).mean())))


def classify(metrics):
    reasons=[]
    severe=(metrics['central_detail']<POLICY['severe_detail']
            and metrics['central_laplacian']<POLICY['severe_laplacian'])
    if severe:reasons.append('very_low_central_detail')
    elif metrics['central_detail']<POLICY['review_detail']:reasons.append('borderline_central_detail')
    if metrics['central_contrast']<POLICY['low_contrast']:reasons.append('low_central_contrast')
    if metrics['native_side']<POLICY['small_native_side']:reasons.append('small_native_image')
    return ('blur_suspect' if severe else 'low_detail_review' if reasons else 'no_blur_flag'),reasons


def apply_quality(row, status, decision=None):
    """Human readability decisions can clear blur only, never geometry/label gates."""
    base=bool(row['pre_quality_identity_training_eligible']) and not row.get('visual_geometry_pending',False)
    rejected=(decision=='too_blurry') or (decision is None and status=='blur_suspect')
    return base and not rejected


def summarize(records):
    return dict(total=len(records),quality_counts=dict(Counter(r['quality']['status'] for r in records)),
                previous_identity_candidates=sum(bool(r['pre_quality_identity_training_eligible']) for r in records),
                identity_candidates_after_screen=sum(bool(r['identity_training_eligible']) for r in records),
                blur_exclusions_from_previous_candidates=sum(bool(r['pre_quality_identity_training_eligible']) and
                    r['quality']['status']=='blur_suspect' for r in records),
                geometry_followups=sum(bool(r.get('visual_geometry_pending')) for r in records),
                per_agent={str(a):dict(Counter(r['quality']['status'] for r in records if r.get('agent')==a))
                           for a in sorted({r.get('agent') for r in records},key=str)},
                human_readable_conflicts=[r['sample_id'] for r in records if r.get('trust')=='human'
                    and r.get('readability')=='readable' and r['quality']['status']=='blur_suspect'],
                labels_changed=False,training_performed=False,default_changed=False,
                thresholds_independently_validated=False)


def run(manifest_path,out,geometry_followups=None):
    manifest_path,out=Path(manifest_path).resolve(),Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh output directory')
    parent_hash=digest(manifest_path);parent=read(manifest_path)
    if not str(parent.get('version','')).startswith('anchored-edge-recrop-'):
        raise ValueError('Expected immutable recrop manifest')
    pending=set();followup_hash=None
    if geometry_followups:
        followup_hash=digest(geometry_followups)
        pending={r['sample_id'] for r in read(geometry_followups)['examples'] if r.get('geometry_accepted') is False}
        if not pending<={r['sample_id'] for r in parent['samples']}:raise ValueError('Unknown geometry followup')
    records=[];files={};ids=set()
    for source in parent['samples']:
        r=copy.deepcopy(source);sid=r['sample_id']
        if sid in ids:raise ValueError('Duplicate sample id')
        ids.add(sid)
        if r.get('candidate_native_path'):
            path=(manifest_path.parent/r['candidate_native_path']).resolve();expected=r['candidate_native_sha256']
        else:path=Path(r['old_native_path']).resolve();expected=r['old_native_sha256']
        if digest(path)!=expected:raise ValueError('Native crop hash mismatch')
        files[str(path)]=expected
        with Image.open(path) as image:metrics=measure(image)
        status,reasons=classify(metrics)
        r.update(pre_quality_identity_training_eligible=bool(r['identity_training_eligible']),
                 visual_geometry_pending=sid in pending,
                 quality=dict(status=status,reasons=reasons,metrics=metrics,native_path=str(path),
                              native_sha256=expected,readability_label_created=False),
                 quality_review=None)
        r['identity_training_eligible']=apply_quality(r,status)
        r['quality_token']=hashlib.sha256(json.dumps([parent_hash,sid,expected,POLICY],sort_keys=True).encode()).hexdigest()
        records.append(r)
    if digest(manifest_path)!=parent_hash:raise ValueError('Parent manifest changed')
    if geometry_followups and digest(geometry_followups)!=followup_hash:raise ValueError('Geometry followups changed')
    for path,expected in files.items():
        if digest(path)!=expected:raise ValueError('Input crop changed')
    records.sort(key=lambda r:r['quality']['metrics']['central_detail'])
    out.mkdir(parents=True,exist_ok=True)
    result=dict(version=POLICY['version'],policy=POLICY,parent_manifest_path=str(manifest_path),
                parent_manifest_sha256=parent_hash,geometry_followups_sha256=followup_hash,
                source_code_sha256=digest(__file__),samples=records,
                use='quality exclusion overlay, not a drop-in training bundle',training_performed=False)
    write(out/'manifest.json',result);write(out/'report.json',summarize(records));gallery(out,result)
    return summarize(records)


def import_review(manifest_path,review_path,out):
    manifest_path,out=Path(manifest_path).resolve(),Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh output directory')
    batch=read(manifest_path);review=read(review_path)
    if review.get('version')!='avatar-quality-review-1' or review.get('manifest_sha256')!=digest(manifest_path):
        raise ValueError('Review batch mismatch')
    by_id={r['sample_id']:r for r in batch['samples']};seen=set()
    for item in review['samples']:
        sid=item['sample_id']
        if sid in seen or sid not in by_id:raise ValueError('Duplicate/unknown review sample')
        seen.add(sid);r=by_id[sid]
        if item.get('quality_token')!=r['quality_token']:raise ValueError('Review sample mismatch')
        if item.get('decision') not in ('readable','too_blurry','clear'):raise ValueError('Invalid quality decision')
        if digest(r['quality']['native_path'])!=r['quality']['native_sha256']:raise ValueError('Reviewed crop changed')
        decision = item['decision']
        if decision == 'clear':
            decision = None
            r['quality_review'] = None
        else:
            r['quality_review'] = dict(decision=decision, prediction_seen=True, annotation_mode='assisted',
                                       review_file_sha256=digest(review_path))
        r['identity_training_eligible'] = apply_quality(r, r['quality']['status'], decision)
    batch['review_parent_manifest_sha256']=digest(manifest_path)
    out.mkdir(parents=True,exist_ok=True);write(out/'manifest.json',batch)
    write(out/'report.json',dict(summarize(batch['samples']),reviewed=len(seen)))
    gallery(out,batch)
    return dict(reviewed=len(seen))


def gallery(out,batch):
    cards=[dict(sample_id=r['sample_id'],agent=r.get('agent'),status=r['quality']['status'],
                native=Path(r['quality']['native_path']).as_uri(),
                before=Path(r['old_native_path']).as_uri(),metrics=r['quality']['metrics'],
                reasons=r['quality']['reasons'],geometry=r['recrop_status'],
                eligible=r['identity_training_eligible'],previous=r['pre_quality_identity_training_eligible'],
                visualGeometry=r.get('visual_geometry_pending',False),token=r['quality_token'],
                decision=(r.get('quality_review') or {}).get('decision','')) for r in batch['samples']]
    template=Path(__file__).with_name('agent_identity_quality_review.html').read_text(encoding='utf-8')
    (out/'review.html').write_text(template.replace('__BATCH_HASH__',digest(out/'manifest.json'))
        .replace('__ROWS__',json.dumps(cards,ensure_ascii=False).replace('</','<\\/')),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--geometry-followups');p.add_argument('--review')
    a=p.parse_args()
    result=import_review(a.manifest,a.review,a.out) if a.review else run(a.manifest,a.out,a.geometry_followups)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
