"""Reject source frames that do not match the calibrated minimap orientation.

This is a visibility/registration gate, not a spatial-error measurement. It
never estimates a replacement homography from detected smokes or players.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import store
from .replay import REPO
from .smoke_dataset import ROOT, read, sha256

VERSION='smoke-layout-2'


def template(map_name, config, repo=REPO):
    import cv2
    import numpy as np
    path=repo/'web/public/minimaps'/f'{map_name}.png'
    if sha256(path)!=config['overview_sha256']:raise ValueError('Canonical minimap changed; recalibration required')
    image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    white=(image[:,:,:3].min(axis=2)>180).astype(np.float32)
    if image.shape[2]==4:white[image[:,:,3]<128]=0
    x,y,w,h=config['rect']
    canonical_to_percent=np.array([[100/image.shape[1],0,0],[0,100/image.shape[0],0],[0,0,1]])
    native_to_crop=np.array([[1,0,-x],[0,1,-y],[0,0,1]])
    matrix=native_to_crop@np.linalg.inv(np.asarray(config['homography']))@canonical_to_percent
    mask=cv2.warpPerspective(white,matrix,(w,h),flags=cv2.INTER_AREA)
    return {'mask':mask,'norm':float(np.linalg.norm(mask)),
            'threshold':max(.25,float(config.get('template_score',.5))*.55)}


def is_cut(previous, current, *, registered_pair, threshold=.25):
    """Keep structural cuts; tolerate a coherent exposure change on a visible map."""
    import numpy as np
    delta = current.astype(np.float32) - previous.astype(np.float32)
    if np.abs(delta).mean() <= 255 * threshold:
        return False
    if not registered_pair:
        return True
    # Clipping a white flash can erase the entire image. Suppress only if
    # both frames still carry appreciable texture after downsampling.
    if min(np.std(im, axis=(0, 1)).mean() for im in (previous, current)) < 12:
        return True
    offset = np.median(delta, axis=(0, 1))
    expected = np.clip(previous.astype(np.float32) + offset, 0, 255)
    return float(np.percentile(np.abs(current - expected), 90)) > 12


def check(image, reference):
    import cv2
    import numpy as np
    mask=reference['mask']
    if image.shape[:2]!=mask.shape:raise ValueError('Native crop dimensions disagree with registration')
    edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),50,130)
    target=cv2.GaussianBlur(edges.astype(np.float32)/255,(3,3),.65)
    score=float(np.sum(target*mask)/max(1e-9,float(np.linalg.norm(target))*reference['norm']))
    # The transparent map sits over changing first-person scenery. Global
    # correlation penalizes unrelated background edges even when the calibrated
    # outline remains visible. Require spatially distributed evidence AT that
    # outline instead of carrying validity forward from an earlier frame.
    bright=((image.min(axis=2)>140)&
            (image.max(axis=2).astype(np.int16)-image.min(axis=2)<90)).astype(np.uint8)
    kernel=np.ones((3,3),np.uint8)
    supported=cv2.dilate(((edges>0)&(cv2.dilate(bright,kernel)>0)).astype(np.uint8),kernel)
    total=float(mask.sum())
    support=float((mask*supported).sum()/max(1e-9,total))
    # Dense unrelated texture can cover nearly every expected pixel by chance.
    # A real registered outline must match better than nearby displacements.
    nearby=sum(float((mask*np.roll(supported,shift,axis=axis)).sum()/max(1e-9,total))
               for axis in (0,1) for shift in (-8,8))/4
    contrast=support-nearby
    quadrants=[]
    for ys in np.array_split(np.arange(mask.shape[0]),2):
        for xs in np.array_split(np.arange(mask.shape[1]),2):
            m=mask[np.ix_(ys,xs)];s=supported[np.ix_(ys,xs)]
            if float(m.sum())>=max(1,total*.02):
                quadrants.append(float((m*s).sum()/m.sum()))
    outline_valid=support>=.70 and contrast>=.12 and len(quadrants)>=3 and min(quadrants)>=.50
    valid=score>=reference['threshold'] or outline_valid
    return {'version':VERSION,'coordinate_transform_valid':valid,'score':score,
            'threshold':reference['threshold'],'outline_support':support,
            'outline_registration_contrast':contrast,
            'outline_quadrants':quadrants,'outline_support_threshold':.70,
            'reason':'calibrated_outline_supported' if outline_valid and score<reference['threshold'] else
                     'calibrated_outline_visible' if valid else 'rotated_hidden_or_changed_layout'}


def audit(root=ROOT, source_root=store.ROOT):
    import cv2
    from .replay import context
    cv2.setNumThreads(4)
    data=read(root/'manifest.json');references={};counts=Counter()
    for row in data['images']:
        mid=row['map_id']
        if mid not in references:
            cfg=read(source_root/'configs'/f'{mid}.json')
            references[mid]=template(context(mid,1)['map_name'],cfg['minimap'])
        image=cv2.imread(str(root/row['image']))
        if image is None:raise ValueError('Source crop missing')
        row['layout_check']=check(image,references[mid])
        counts[f"{mid}:{row['layout_check']['reason']}"]+=1
    # Merge metadata only, preserving reviews completed during the image scan.
    with store.locked(root/'dataset-review'):
        current=read(root/'manifest.json');indexed={r['id']:r for r in data['images']}
        for row in current['images']:
            prior=indexed.get(row['id'])
            if prior and prior['image_sha256']==row['image_sha256']:row['layout_check']=prior['layout_check']
        store.atomic_json(root/'manifest.json',current)
    report={'version':VERSION,'counts':dict(counts),'interpretation':'visibility gate only; false rejection rate and center error not yet measured'}
    store.atomic_json(root/'layout-audit.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args();print(json.dumps(audit(a.root),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
