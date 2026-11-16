"""Lossless source-pixel square crops anchored to the pinned circle-center model.

This produces public training candidates, not verified identity or native-video
geometry. It deliberately does not use the ring-classifier preprocessing path.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


POLICY = {
    'version': 'agent-identity-model-center-square-1',
    'max_center_distance_short_side': 0.35,
    'square_side_relative_to_longest_label_side': 1.3,
    'context_note': '15 percent nominal context per side; off-center label containment can enlarge square',
    'padding_rgb': [127, 127, 127],
    'resampling': 'none',
    'coordinate_space': 'source_image_pixels_not_recovered_native_video',
    'classifier_ring_preprocess_compatible': False,
    'detector_box_is_position_proxy_not_avatar_diameter': True,
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def load_candidate(active):
    active = Path(active).resolve()
    pointer = read(active)
    if pointer.get('status') != 'enabled' or pointer.get('protocol') != 'circle-center-v2':
        raise ValueError('Enabled circle-center-v2 pointer required')
    candidate_path = Path(pointer['run']) / 'folds/final-all-27/candidate-model.json'
    candidate = read(candidate_path)
    weights = Path(candidate['weights'])
    if not (digest(weights) == candidate['model_sha256'] == pointer['model_sha256']):
        raise ValueError('Model SHA256 mismatch; fallback forbidden')
    provenance = dict(active_path=str(active), active_sha256=digest(active),
                      candidate_path=str(candidate_path.resolve()), candidate_sha256=digest(candidate_path),
                      weights_path=str(weights.resolve()), model_sha256=candidate['model_sha256'])
    return candidate, provenance


def match_centers(samples, detections):
    """Require a unique center in the source box and a unique claimant.

    Multiple centers anywhere in a source box quarantine it, even if just one
    passes the tighter distance gate. No nearest-center fallback is allowed.
    """
    centers = [((d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2)
               for d in detections]
    proposals, statuses = {}, {}
    claimants = defaultdict(list)
    for index, sample in enumerate(samples):
        x1, y1, x2, y2 = map(float, sample['bbox_xyxy'])
        if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
            raise ValueError('Invalid source bbox')
        inside = [j for j, (x, y) in enumerate(centers) if x1 <= x <= x2 and y1 <= y <= y2]
        # Track all box claims, including boxes which fail the distance gate.
        for j in inside:
            claimants[j].append(index)
        if len(inside) > 1:
            statuses[index] = 'ambiguous_multiple_centers'
        elif not inside:
            statuses[index] = 'unmatched_no_center'
        else:
            j = inside[0]
            distance = math.dist(centers[j], ((x1+x2)/2, (y1+y2)/2)) / min(x2-x1, y2-y1)
            if distance > POLICY['max_center_distance_short_side']:
                statuses[index] = 'unmatched_distance_gate'
            else:
                proposals[index] = (j, distance)
    for index, (j, distance) in proposals.items():
        statuses[index] = 'ambiguous_shared_center' if len(claimants[j]) > 1 else 'matched'
    return [dict(status=statuses[i], **(
        dict(detection_index=proposals[i][0], normalized_center_distance=proposals[i][1],
             center_xy=list(centers[proposals[i][0]])) if statuses[i] == 'matched' else {}))
        for i in range(len(samples))]


def square_geometry(box, center):
    x1, y1, x2, y2 = map(float, box)
    cx, cy = map(float, center)
    side = math.ceil(max((x2-x1) * 1.3, (y2-y1) * 1.3,
                         2 * max(cx-x1, x2-cx, cy-y1, y2-cy)))
    # Rounding may clip a fractional source-box edge; enlarge until contained.
    while True:
        left, top = math.floor(cx-side/2+0.5), math.floor(cy-side/2+0.5)
        bounds = [left, top, left+side, top+side]
        if left <= x1 and top <= y1 and left+side >= x2 and top+side >= y2:
            return bounds
        side += 1


def native_square(image, bounds):
    left, top, right, bottom = bounds
    side = right-left
    if side != bottom-top or side <= 0:
        raise ValueError('Expected positive integer square bounds')
    result = Image.new('RGB', (side, side), tuple(POLICY['padding_rgb']))
    clipped = [max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)]
    if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
        result.paste(image.crop(clipped), (clipped[0]-left, clipped[1]-top))
    padding = [max(0, -left), max(0, -top), max(0, right-image.width), max(0, bottom-image.height)]
    return result, padding


def validate_detections(rows, width, height, confidence):
    for row in rows:
        box = row['box']
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError('Invalid cached detection box')
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            raise ValueError('Detection outside source image')
        if not math.isfinite(row['score']) or not confidence <= row['score'] <= 1:
            raise ValueError('Invalid cached detection confidence')


def gallery(out, samples):
    cards = []
    for row in samples:
        crop = row['square_crop']
        card = dict(agent=str(row.get('candidate_agent', 'unknown')), sample_id=str(row['sample_id']),
                    status=crop['status'], score=crop.get('model_score'), size=crop.get('size_px'),
                    confidence_tier=crop.get('confidence_tier', 'no_crop'))
        if crop['status'] == 'matched':
            card.update(square=Path(crop['path']).relative_to(out).as_posix(),
                        original=Path(crop['source_bbox_crop_path']).relative_to(out).as_posix())
        cards.append(card)
    content = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>圆心模型正方形裁图核对</title>
<style>body{background:#171a20;color:#eee;font:14px sans-serif;margin:24px}#cards{display:flex;flex-wrap:wrap;gap:12px}article{background:#252933;padding:10px;width:300px}p{overflow-wrap:anywhere}figure{display:inline-block;margin:6px}img{width:128px;height:128px;object-fit:contain;image-rendering:pixelated;background:#7f7f7f}figcaption{width:128px;font-size:11px}body.smooth img{image-rendering:auto}</style>
<h1>圆心模型正方形裁图候选</h1><p>PNG保持源图像素，不缩放、不插值；越界用127灰色补齐。这里只将预览显示为128×128。公开数据可能已拉伸，原视频比例未恢复，标签未经人工确认。</p>
<p>分数0.25–0.75属于低置信候选；匹配成功不代表身份或几何验收。左侧原标签框，右侧圆心模型定位的正方形。</p>
<label><input type="checkbox" checked onchange="document.body.classList.toggle('smooth',!this.checked)">最近邻预览</label>
<label>类别 <select id="agent"></select></label><label>状态 <select id="status"></select></label>
<label>置信层 <select id="confidence"><option value="high_confidence_candidate">高置信候选（默认）</option><option value="review_required">低置信待复查</option><option value="">全部</option></select></label>
<button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><div id="cards"></div>
<script>const rows=__ROWS__;let page=0;const agent=document.getElementById('agent'),status=document.getElementById('status'),confidence=document.getElementById('confidence');confidence.onchange=()=>{page=0;render()};
for(const [el,key] of [[agent,'agent'],[status,'status']]){el.add(new Option('全部',''));for(const value of [...new Set(rows.map(r=>r[key]))].sort())el.add(new Option(value,value));el.onchange=()=>{page=0;render()}}
function render(){const selected=rows.filter(r=>(!agent.value||r.agent===agent.value)&&(!status.value||r.status===status.value)&&(!confidence.value||r.confidence_tier===confidence.value));const pages=Math.max(1,Math.ceil(selected.length/40));page=Math.max(0,Math.min(page,pages-1));const host=document.getElementById('cards');host.replaceChildren();for(const row of selected.slice(page*40,page*40+40)){const card=document.createElement('article'),p=document.createElement('p');p.textContent=row.agent+' · '+row.sample_id+' · '+row.status+(row.score==null?'':' · score '+row.score.toFixed(3));card.append(p);if(row.square){for(const [src,label] of [[row.original,'原标签框'],[row.square,'正方形 '+row.size+' px']]){const figure=document.createElement('figure'),img=document.createElement('img'),caption=document.createElement('figcaption');img.src=src;img.loading='lazy';caption.textContent=label;figure.append(img,caption);card.append(figure)}}host.append(card)}document.getElementById('page').textContent=' '+(page+1)+' / '+pages+' · '+selected.length+'条 ';document.getElementById('prev').disabled=page===0;document.getElementById('next').disabled=page===pages-1}
document.getElementById('prev').onclick=()=>{page--;render()};document.getElementById('next').onclick=()=>{page++;render()};render();</script></html>\n'''
    (out/'gallery.html').write_text(content.replace('__ROWS__', json.dumps(cards, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')


def run(*, manifest, out, active, device='cpu', limit_images=None, detections=None):
    from .player_icon_circle_v2 import POLICY as detector_policy
    from .trajectory_stage1_video import _detect, _load_detector
    import numpy as np

    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty; existing artifacts are preserved')
    if limit_images is not None and limit_images <= 0:
        raise ValueError('limit-images must be positive')
    source = read(manifest)
    result = copy.deepcopy(source)
    candidate, provenance = load_candidate(active)
    inference = dict(imgsz=640, confidence=detector_policy['confidence'], iou=detector_policy['iou'],
                     agnostic_nms=True, max_det=300, input='full_source_image', device=str(device))
    cache = read(detections) if detections else None
    if cache and (cache.get('version') != 'agent-identity-square-detections-1'
                  or cache.get('model') != provenance
                  or {k: v for k, v in cache.get('inference', {}).items() if k != 'device'} !=
                     {k: v for k, v in inference.items() if k != 'device'}):
        raise ValueError('Cached inference provenance mismatch')
    groups = defaultdict(list)
    ids = set()
    for row in result['samples']:
        if row['sample_id'] in ids:
            raise ValueError('Duplicate sample_id')
        ids.add(row['sample_id'])
        groups[str(Path(row['image_path']).resolve())].append(row)
        row['square_crop'] = dict(status='out_of_scope')
    chosen = list(groups)[:limit_images]
    out.mkdir(parents=True, exist_ok=True)
    (out/'crops').mkdir()
    (out/'bbox-crops').mkdir()
    receipt = dict(version='agent-identity-square-detections-1', model=provenance,
                   inference=inference, images={})
    model = None
    statuses, confidence_strata, boundary_count, inferred, reused = Counter(), Counter(), 0, 0, 0
    for number, path in enumerate(chosen, 1):
        file_hash = digest(path)
        rows = groups[path]
        for row in rows:
            if row.get('image_sha256') != file_hash:
                raise ValueError(f'Source image hash mismatch: {path}')
        with Image.open(path) as source_image:
            image = source_image.convert('RGB')
        for row in rows:
            box = row['bbox_xyxy']
            if len(box) != 4 or not all(math.isfinite(float(v)) for v in box) or not (
                    0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
                raise ValueError('Source bbox outside source image or invalid')
            if row.get('pixel_sha256') and row['pixel_sha256'] != pixel_hash(image.crop(box)):
                raise ValueError('Source bbox pixel hash mismatch')
            if row.get('image_pixel_sha256') and row['image_pixel_sha256'] != pixel_hash(image):
                raise ValueError('Source image pixel hash mismatch')
        cached = cache.get('images', {}).get(path) if cache else None
        if cached:
            if cached['image_sha256'] != file_hash or cached['size'] != list(image.size):
                raise ValueError('Cached source image mismatch')
            detected = cached['detections']
            reused += 1
        else:
            if model is None:
                model = _load_detector(candidate)
            detected = _detect(model, np.asarray(image)[:, :, ::-1].copy(), device)
            inferred += 1
        validate_detections(detected, image.width, image.height, detector_policy['confidence'])
        receipt['images'][path] = dict(image_sha256=file_hash, size=list(image.size), detections=detected)
        for row, match in zip(rows, match_centers(rows, detected)):
            statuses[match['status']] += 1
            crop = dict(match, source_bbox_xyxy=list(row['bbox_xyxy']), source_image_sha256=file_hash,
                        source_bbox_integer_xyxy=[math.floor(row['bbox_xyxy'][0]), math.floor(row['bbox_xyxy'][1]),
                                                  math.ceil(row['bbox_xyxy'][2]), math.ceil(row['bbox_xyxy'][3])],
                        source_bbox_pixel_sha256=pixel_hash(image.crop(row['bbox_xyxy'])),
                        coordinate_space=POLICY['coordinate_space'])
            row['square_crop'] = crop
            if match['status'] != 'matched':
                continue
            center = match['center_xy']
            score = detected[match['detection_index']]['score']
            high_confidence = score >= detector_policy['adjustment_confidence']
            confidence_band = 'high_at_least_0.75' if high_confidence else 'candidate_0.25_to_0.75'
            confidence_strata[confidence_band] += 1
            bounds = square_geometry(row['bbox_xyxy'], center)
            square, padding = native_square(image, bounds)
            stem = hashlib.sha256(str(row['sample_id']).encode()).hexdigest()[:24]
            target = out/'crops'/f'{stem}.png'
            square.save(target)
            bbox_target = out/'bbox-crops'/f'{stem}.png'
            box = row['bbox_xyxy']
            bbox_int = [math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])]
            image.crop(bbox_int).save(bbox_target)
            actual_center = [(bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2]
            boundary_count += bool(any(padding))
            crop.update(path=str(target), sha256=digest(target), size_px=square.width,
                        integer_bbox_xyxy=bounds, actual_center_xy=actual_center,
                        center_rounding_error_xy=[actual_center[i]-center[i] for i in (0, 1)],
                        padding_ltrb=padding, model_score=score, confidence_band=confidence_band,
                        confidence_tier='high_confidence_candidate' if high_confidence else 'review_required',
                        detector_bbox_xyxy=detected[match['detection_index']]['box'],
                        model_sha256=provenance['model_sha256'], match_provenance='unique_inside_bbox_and_short_side_distance_gate',
                        source_bbox_crop_path=str(bbox_target), source_bbox_crop_sha256=digest(bbox_target),
                        source_bbox_crop_integer_xyxy=bbox_int)
        if number % 50 == 0 or number == len(chosen):
            print(f'Processed {number}/{len(chosen)} images; {statuses["matched"]} matched', flush=True)
    receipt_path = out/'detections.json'
    write(receipt_path, receipt)
    result['square_policy'] = POLICY
    result['square_high_confidence_sample_ids'] = [row['sample_id'] for row in result['samples']
                                                  if row['square_crop'].get('confidence_tier') == 'high_confidence_candidate']
    result['square_provenance'] = dict(parent_manifest_path=str(manifest), parent_manifest_sha256=digest(manifest),
                                     model=provenance, inference=inference, detections_sha256=digest(receipt_path))
    report = dict(version=POLICY['version'], total_input_samples=len(result['samples']), total_input_images=len(groups),
                  scope_images=len(chosen), scope_samples=sum(len(groups[p]) for p in chosen),
                  out_of_scope_samples=len(result['samples'])-sum(len(groups[p]) for p in chosen),
                  statuses=dict(statuses), matched=statuses['matched'],
                  ambiguous=sum(v for k, v in statuses.items() if k.startswith('ambiguous')),
                  unmatched=sum(v for k, v in statuses.items() if k.startswith('unmatched')),
                  boundary_padded=boundary_count, inference_images=inferred, cached_images=reused,
                  matched_confidence_strata=dict(confidence_strata),
                  high_confidence_crop_candidates=confidence_strata['high_at_least_0.75'],
                  low_confidence_crops_require_review=confidence_strata['candidate_0.25_to_0.75'],
                  high_confidence_threshold=detector_policy['adjustment_confidence'],
                  geometry_acceptance_established=False,
                  label_upgrades=0, original_metadata_preserved=True, policy=POLICY)
    write(out/'candidate.json', result)
    write(out/'report.json', report)
    gallery(out, result['samples'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--active', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit-images', type=int)
    parser.add_argument('--detections', help='Reuse hash-bound full-image detection receipt')
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
