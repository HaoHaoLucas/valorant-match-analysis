"""Small, reversible avatar-centre corrections from native image evidence.

Only a well-supported, isolated circular rim may move an existing RIB proposal.
This adds no boxes, assigns no identities and never creates human labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import cv2
import numpy as np

from . import store
from .smoke_dataset import read, sha256

VERSION = 'avatar-ring-assistance-1'
POLICY = dict(max_shift_px=6.0, min_neighbour_distance_px=24.0,
              radii_px=[7.5, 8.0, 8.5, 9.0, 9.5], min_ring_support=.875,
              min_sector_support=.5, min_ring_score=160.0,
              min_score_gain=1.08, min_peak_ratio=1.12, box_size_px=18)


def annotation_id(row, annotation, index):
    return annotation.get('annotation_id') or (
        f"rib:{row['id']}:{annotation['rib_player_id']}" if annotation.get('rib_player_id') is not None
        else f"source:{row['id']}:{index}")


def _midpoint(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def _ring_candidates(gx, gy, centers):
    """Robust radial-gradient score; ignore strongest/weakest angular outliers."""
    angles = np.arange(48)*2*np.pi/48
    ct, st = np.cos(angles), np.sin(angles)
    centers = np.asarray(centers, dtype=np.float32)
    out = []
    for radius in POLICY['radii_px']:
        xx = (centers[:, 0, None] + radius*ct).astype(np.float32)
        yy = (centers[:, 1, None] + radius*st).astype(np.float32)
        dx = cv2.remap(gx, xx, yy, cv2.INTER_LINEAR)
        dy = cv2.remap(gy, xx, yy, cv2.INTER_LINEAR)
        dot = np.abs(dx*ct + dy*st)
        alignment = dot/(np.hypot(dx, dy)+1e-3)
        supported = (dot > 70) & (alignment > .8)
        scores = np.sort(dot*alignment, axis=1)[:, 8:-8].mean(axis=1)
        coverage = supported.mean(axis=1)
        sectors = supported.reshape(-1, 8, 6).mean(axis=2).min(axis=1)
        for center, score, support, sector in zip(centers, scores, coverage, sectors):
            out.append(dict(center=center.tolist(), radius_px=radius, ring_score=float(score),
                            ring_support=float(support), min_sector_support=float(sector)))
    return sorted(out, key=lambda x: (-x['ring_score'], x['center'], x['radius_px']))


def refine_row(row, image):
    if image is None or image.shape[:2] != (row['height'], row['width']):
        raise ValueError('Visual assistance image dimensions changed')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    annotations = row['annotations']
    centers = [_midpoint(a['box']) for a in annotations]
    result = []
    for i, annotation in enumerate(annotations):
        original = list(annotation['box'])
        cx, cy = centers[i]
        hint = dict(annotation_id=annotation_id(row, annotation, i), original_box=original,
                    box=original, method='local_avatar_ring_v1', status='unchanged', shift_px=0.0)
        result.append(hint)
        if annotation.get('identity_reviewed') or row.get('initial_review'):
            hint['reason'] = '保留已有人工核验'
            continue
        if annotation.get('prefill_conflict'):
            hint['reason'] = '身份或生命状态存在冲突'
            continue
        if any(abs(original[k+2]-original[k]-18) > .01 for k in (0, 1)):
            hint['reason'] = '保留已有非18像素框'
            continue
        if any(j != i and math.dist(centers[j], centers[i]) < POLICY['min_neighbour_distance_px']
               for j in range(len(centers))):
            hint['reason'] = '头像相邻或重叠，保留原框'
            continue
        candidates = [(x, y) for x in np.arange(round(cx)-6, round(cx)+6.01, .5)
                      for y in np.arange(round(cy)-6, round(cy)+6.01, .5)
                      if math.hypot(x-cx, y-cy) <= POLICY['max_shift_px']
                      and 11 <= x < row['width']-11 and 11 <= y < row['height']-11]
        if not candidates:
            hint['reason'] = '图像边缘，圆环证据不完整'
            continue
        fits = _ring_candidates(gx, gy, candidates)
        best = fits[0]
        hint.update({k: v for k, v in best.items() if k != 'center'})
        if (best['ring_support'] < POLICY['min_ring_support']
                or best['min_sector_support'] < POLICY['min_sector_support']
                or best['ring_score'] < POLICY['min_ring_score']):
            hint['reason'] = '头像圆环轮廓不够清楚，保留原框'
            continue
        x, y = best['center']
        # Require a textured portrait plus a coloured rim, rather than a map dot.
        yy, xx = np.mgrid[:gray.shape[0], :gray.shape[1]]
        distance = np.hypot(xx-x, yy-y)
        core = gray[distance <= 5.5]
        rim = hsv[(distance >= 7) & (distance <= 10)]
        if core.std() < 20 or np.mean((rim[:, 1] >= 40) & (rim[:, 2] >= 80)) < .35:
            hint['reason'] = '缺少清晰头像纹理或彩色边缘'
            continue
        other = next((f for f in fits if math.dist(f['center'], best['center']) >= 2.5), None)
        if other and best['ring_score'] < other['ring_score']*POLICY['min_peak_ratio']:
            hint['reason'] = '存在多个可能圆心，保留原框'
            continue
        baseline = _ring_candidates(gx, gy, [(cx, cy)])[0]['ring_score']
        hint['original_ring_score'] = baseline
        shift = math.dist((cx, cy), (x, y))
        if shift < .75 or best['ring_score'] < baseline*POLICY['min_score_gain']:
            hint['reason'] = '原中心已接近清晰圆环'
            continue
        hint.update(box=[x-9, y-9, x+9, y+9], shift_px=shift, status='adjusted',
                    reason='依据清晰、唯一的头像圆环微调中心；仍需核验')
    return dict(image_sha256=row['image_sha256'], annotations=result)


def prepare(root: Path):
    """Write additive hints; leave source packets, images and browser IDs intact."""
    root = Path(root)
    data = read(root/'proposals.json')
    if data.get('version') != 'rib-snapshot-training-1':
        raise ValueError('Visual assistance is limited to snapshot training supplements')
    rows = {}
    for row in data['rows']:
        if row['split'] != 'train':
            raise ValueError('Evaluation frames cannot enter visual assistance')
        path = Path(row['image_path'])
        if sha256(path) != row['image_sha256']:
            raise ValueError('Visual assistance source pixels changed')
        rows[row['id']] = refine_row(row, cv2.imread(str(path)))
    hints = dict(version=VERSION, policy=POLICY, proposals_sha256=sha256(root/'proposals.json'),
                 selection_sha256=sha256(root/'selection.json'),
                 algorithm_sha256=sha256(Path(__file__)), rows=rows)
    hints['summary'] = dict(Counter(a['status'] for r in rows.values() for a in r['annotations']))
    hints['sha256'] = store.digest(hints)
    store.atomic_json(root/'visual-assistance'/f"{hints['sha256']}.json", hints)
    store.atomic_json(root/'visual-assistance.json', hints)
    return hints


def load_verified(root: Path):
    hints = read(root/'visual-assistance.json')
    if not hints:
        return None
    if (hints.get('version') != VERSION
            or hints.get('sha256') != store.digest({k: v for k, v in hints.items() if k != 'sha256'})
            or hints['proposals_sha256'] != sha256(root/'proposals.json')
            or hints['selection_sha256'] != sha256(root/'selection.json')):
        raise ValueError('Visual assistance source digest changed')
    for row in read(root/'proposals.json')['rows']:
        if hints['rows'].get(row['id'], {}).get('image_sha256') != row['image_sha256']:
            raise ValueError('Visual assistance image binding changed')
        if sha256(Path(row['image_path'])) != row['image_sha256']:
            raise ValueError('Visual assistance source pixels changed')
    return hints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    hints = prepare(args.root)
    from .player_icon_rib_review import write_pages
    pages = write_pages(args.root)
    print(dict(summary=hints['summary'], pages=pages['pages']))


if __name__ == '__main__':
    main()
