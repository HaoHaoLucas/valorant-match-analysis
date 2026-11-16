"""Create compact native-pixel candidates using existing model centers, without inference.

The bbox short side is a scale proposal, not a measured portrait disk diameter.
Existing identity, geometry and review metadata remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .agent_identity_square import digest, native_square, pixel_hash, read, write


POLICY = dict(version='agent-identity-compact-1', short_bbox_side_multiplier=1.10,
              conservative_long_bbox_side_multiplier=1.05, conservative_aspect_threshold=1.50,
              elongated_aspect_threshold=1.30, displaced_center_short_side_threshold=0.20,
              resampling='none', padding_rgb=[127, 127, 127],
              coordinate_space='source_image_pixels_not_recovered_native_video',
              geometry_status='bbox_based_scale_proposal_not_measured_disk_radius',
              model_proxy_used_for_scale=False, detector_inference=False,
              portrait_containment_guaranteed=False, geometry_acceptance_established=False)


def compact_geometry(box, center, visual_flags=()):
    """Round the existing center once; never expand to contain arrow/background bbox."""
    if len(box) != 4 or len(center) != 2 or not all(math.isfinite(float(v)) for v in [*box, *center]):
        raise ValueError('Invalid bbox or existing center')
    x1, y1, x2, y2 = map(float, box)
    cx, cy = map(float, center)
    short, long = sorted((x2-x1, y2-y1))
    if short <= 0:
        raise ValueError('Invalid bbox size')
    conservative = long/short > POLICY['conservative_aspect_threshold'] or 'visual_portrait_clipping' in visual_flags
    proposed = (POLICY['conservative_long_bbox_side_multiplier']*long if conservative else
                POLICY['short_bbox_side_multiplier']*short)
    side = math.ceil(proposed)
    left, top = math.floor(cx-side/2+0.5), math.floor(cy-side/2+0.5)
    distance = math.dist((cx, cy), ((x1+x2)/2, (y1+y2)/2)) / short
    flags = []
    if long / short > POLICY['elongated_aspect_threshold']:
        flags.append('elongated_bbox_scale_uncertain')
    if distance > POLICY['displaced_center_short_side_threshold']:
        flags.append('model_center_displaced_from_bbox')
    if not (x1 <= cx <= x2 and y1 <= cy <= y2):
        raise ValueError('Existing matched center outside original bbox')
    return [left, top, left+side, top+side], dict(
        flags=flags, bbox_aspect_ratio=long/short, center_offset_short_side=distance,
        proposed_side_before_rounding=proposed,
        geometry_method='elongated_conservative' if conservative else 'short_bbox_compact')


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(count=0)
    return dict(count=len(values), min=values[0], p10=values[int((len(values)-1)*.1)],
                median=values[(len(values)-1)//2], p90=values[int((len(values)-1)*.9)], max=values[-1])


def load_receipt(manifest, source):
    provenance = source['square_provenance']
    receipt_path = manifest.parent/'detections.json'
    if digest(receipt_path) != provenance['detections_sha256']:
        raise ValueError('Existing detection receipt hash mismatch')
    receipt = read(receipt_path)
    if receipt.get('version') != 'agent-identity-square-detections-1' or receipt['model'] != provenance['model']:
        raise ValueError('Existing detection receipt model mismatch')
    return receipt


def verify_center(row, receipt_image, model_hash):
    old = row['square_crop']
    index = old['detection_index']
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(receipt_image['detections']):
        raise ValueError('Existing detection index invalid')
    detection = receipt_image['detections'][index]
    box = detection['box']
    center = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    if (old['center_xy'] != center or old['detector_bbox_xyxy'] != box or
            old['model_sha256'] != model_hash or old['model_score'] != detection['score']):
        raise ValueError('Existing model center/provenance differs from detection receipt')


def gallery(out, samples):
    def relative(path):
        return Path(os.path.relpath(path, out)).as_posix()
    cards = []
    for row in samples:
        crop = row['compact_crop']
        card = dict(sample_id=str(row['sample_id']), agent=str(row.get('candidate_agent', 'unknown')),
                    status=crop['status'], flags=crop.get('flags', []),
                    eligible=crop.get('default_gallery_eligible', True),
                    tier=crop.get('confidence_tier', 'no_crop'), score=crop.get('model_score'))
        if crop['status'] == 'matched':
            card.update(images=[[relative(crop['source_bbox_crop_path']), '原标签框', crop['source_bbox_size_px']],
                                [relative(crop['old_crop_path']), '旧宽方图', crop['old_size_px']],
                                [relative(crop['path']), '保守收紧（待复查）' if crop['geometry_method'] == 'elongated_conservative' else '紧凑候选', crop['new_size_px']]])
        cards.append(card)
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>紧凑头像候选核对</title>
<style>body{background:#171a20;color:#eee;font:14px sans-serif;margin:24px}#cards{display:flex;flex-wrap:wrap;gap:12px}article{background:#252933;padding:10px;width:442px}p{overflow-wrap:anywhere}figure{display:inline-block;margin:6px}img{width:128px;height:128px;object-fit:contain;image-rendering:pixelated;background:#7f7f7f}figcaption{width:128px;font-size:11px}body.smooth img{image-rendering:auto}label{margin-right:14px}</style>
<h1>紧凑头像裁剪候选</h1><p>沿用既有模型圆心，常规边长为原框短边 × 1.10 向上取整；长宽比超过 1.5 或目视发现头像截断时，改用长边 × 1.05 保守收紧，并列为几何待复查。这是框尺度建议，并非真实头像直径。PNG 直接取源图整数像素，不缩放、不插值；128×128 仅用于等大预览。</p>
<p>高模型分数仍可能定位到箭头或技能。拉长框、偏心、邻居靠近、越界均提示复查；没有这些标记也不保证头像完整。身份、几何和人工确认状态保持原值。</p>
<label><input type="checkbox" checked onchange="document.body.classList.toggle('smooth',!this.checked)">最近邻预览</label>
<label>英雄 <select id="agent"></select></label><label>状态 <select id="status"></select></label>
<label>置信层 <select id="tier"><option value="high_confidence_candidate">高置信候选（默认）</option><option value="review_required">低置信待复查</option><option value="">全部</option></select></label>
<label>标记 <select id="flag"><option value="">全部</option><option value="any">有复查标记</option><option value="none">无附加标记</option></select></label>
<label><input id="suspect" type="checkbox">显示几何待复查（保守收紧或可疑圆心）</label>
<button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><div id="cards"></div>
<script>const rows=__ROWS__;let page=0;const controls=Object.fromEntries(['agent','status','tier','flag'].map(k=>[k,document.getElementById(k)]));
for(const key of ['agent','status']){const el=controls[key];el.add(new Option('全部',''));for(const value of [...new Set(rows.map(r=>r[key]))].sort())el.add(new Option(value,value))}
for(const value of [...new Set(rows.flatMap(r=>r.flags))].sort())controls.flag.add(new Option(value,value));for(const el of Object.values(controls))el.onchange=()=>{page=0;render()};
document.getElementById('suspect').onchange=()=>{page=0;render()};
function render(){const v=Object.fromEntries(Object.entries(controls).map(([k,e])=>[k,e.value]));const selected=rows.filter(r=>(document.getElementById('suspect').checked||r.eligible)&&(!v.agent||r.agent===v.agent)&&(!v.status||r.status===v.status)&&(!v.tier||r.tier===v.tier)&&(!v.flag||(v.flag==='any'?r.flags.length>0:v.flag==='none'?r.flags.length===0:r.flags.includes(v.flag))));const pages=Math.max(1,Math.ceil(selected.length/40));page=Math.max(0,Math.min(page,pages-1));const host=document.getElementById('cards');host.replaceChildren();for(const row of selected.slice(page*40,page*40+40)){const card=document.createElement('article'),p=document.createElement('p');p.textContent=row.agent+' · '+row.sample_id+' · '+row.status+(row.score==null?'':' · score '+row.score.toFixed(3))+' · '+row.flags.join(', ');card.append(p);for(const [src,label,size] of row.images||[]){const f=document.createElement('figure'),im=document.createElement('img'),c=document.createElement('figcaption');im.src=src;im.loading='lazy';c.textContent=label+' '+size.join('×')+' px';f.append(im,c);card.append(f)}host.append(card)}document.getElementById('page').textContent=' '+(page+1)+' / '+pages+' · '+selected.length+' 条 ';document.getElementById('prev').disabled=page===0;document.getElementById('next').disabled=page===pages-1}
document.getElementById('prev').onclick=()=>{page--;render()};document.getElementById('next').onclick=()=>{page++;render()};render();</script></html>'''
    (out/'gallery.html').write_text(html.replace('__ROWS__', json.dumps(cards, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')


def run(*, manifest, out, limit_images=None, visual_flags=None):
    manifest, out = Path(manifest).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty; existing artifacts are preserved')
    if limit_images is not None and limit_images <= 0:
        raise ValueError('limit-images must be positive')
    source_hash = digest(manifest)
    source = read(manifest)
    receipt = load_receipt(manifest, source)
    visual = read(visual_flags) if visual_flags else dict(samples={})
    if visual_flags and visual.get('version') != 'agent-identity-compact-visual-flags-1':
        raise ValueError('Invalid visual-flags version')
    if not isinstance(visual.get('samples'), dict) or any(
            not isinstance(v, list) or any(not isinstance(flag, str) or not flag for flag in v)
            for v in visual['samples'].values()):
        raise ValueError('Invalid per-sample visual flags')
    result = copy.deepcopy(source)
    groups, ids = defaultdict(list), set()
    for row in result['samples']:
        if row['sample_id'] in ids:
            raise ValueError('Duplicate sample_id')
        if 'compact_crop' in row:
            raise ValueError('Input already has compact_crop; supply original square candidate manifest')
        ids.add(row['sample_id'])
        groups[str(Path(row['image_path']).resolve())].append(row)
        row['compact_crop'] = dict(status='out_of_scope')
    if set(visual['samples']) - ids:
        raise ValueError('Visual flags reference unknown sample IDs')
    chosen = list(groups)[:limit_images]
    out.mkdir(parents=True, exist_ok=True)
    (out/'crops').mkdir()
    statuses, flags, tiers, methods, old_sizes, new_sizes, ratios = Counter(), Counter(), Counter(), Counter(), [], [], []
    verified, old_verified, preserved_files = 0, 0, {}
    for number, path in enumerate(chosen, 1):
        rows = groups[path]
        image_hash = digest(path)
        with Image.open(path) as opened:
            image = opened.convert('RGB')
        image_pixels_hash = pixel_hash(image)
        receipt_image = receipt['images'][path]
        if receipt_image['image_sha256'] != image_hash or receipt_image['size'] != list(image.size):
            raise ValueError('Detection receipt source image mismatch')
        for row in rows:
            old = row.get('square_crop', {})
            if row.get('image_sha256') != image_hash or old.get('source_image_sha256', image_hash) != image_hash:
                raise ValueError(f'Source image hash mismatch: {path}')
            if row.get('image_pixel_sha256', image_pixels_hash) != image_pixels_hash:
                raise ValueError('Source image pixel hash mismatch')
            crop = dict(status=old.get('status', 'unmatched_no_existing_center'))
            row['compact_crop'] = crop
            statuses[crop['status']] += 1
            if crop['status'] != 'matched':
                continue
            verify_center(row, receipt_image, receipt['model']['model_sha256'])
            bounds, geometry = compact_geometry(row['bbox_xyxy'], old['center_xy'], visual['samples'].get(row['sample_id'], []))
            if not (0 <= row['bbox_xyxy'][0] < row['bbox_xyxy'][2] <= image.width and
                    0 <= row['bbox_xyxy'][1] < row['bbox_xyxy'][3] <= image.height):
                raise ValueError('Source bbox outside source image')
            if row.get('pixel_sha256', pixel_hash(image.crop(row['bbox_xyxy']))) != pixel_hash(image.crop(row['bbox_xyxy'])):
                raise ValueError('Source bbox pixel hash mismatch')
            for key, hash_key in [('path', 'sha256'), ('source_bbox_crop_path', 'source_bbox_crop_sha256')]:
                old_path = str(Path(old[key]).resolve())
                if old_path not in preserved_files:
                    preserved_files[old_path] = digest(old_path)
                if preserved_files[old_path] != old[hash_key]:
                    raise ValueError('Existing crop hash mismatch')
            with Image.open(old['path']) as previous:
                old_size = list(previous.size)
            with Image.open(old['source_bbox_crop_path']) as previous_bbox:
                bbox_size = list(previous_bbox.size)
            if old_size != [old['size_px']]*2:
                raise ValueError('Existing square dimensions mismatch')
            old_verified += 1
            square, padding = native_square(image, bounds)
            flag_list = list(dict.fromkeys(geometry.pop('flags') + visual['samples'].get(row['sample_id'], [])))
            if any(padding):
                flag_list.append('source_boundary_partial_crop')
            if any(old.get('padding_ltrb', [])):
                flag_list.append('original_square_boundary_partial')
            if any(row['bbox_xyxy'][i] <= 0 for i in (0, 1)) or row['bbox_xyxy'][2] >= image.width or row['bbox_xyxy'][3] >= image.height:
                flag_list.append('source_bbox_touches_boundary')
            for neighbor in rows:
                other = neighbor.get('square_crop', {})
                if neighbor is row or other.get('status') != 'matched':
                    continue
                ncx, ncy = other['center_xy']
                nb = neighbor['bbox_xyxy']
                neighbor_radius = POLICY['short_bbox_side_multiplier']*min(nb[2]-nb[0], nb[3]-nb[1])/2
                nearest_x, nearest_y = max(bounds[0], min(ncx, bounds[2])), max(bounds[1], min(ncy, bounds[3]))
                if math.dist((ncx, ncy), (nearest_x, nearest_y)) < neighbor_radius:
                    flag_list.append('neighbor_portrait_region_may_overlap')
                    break
            target = out/'crops'/(hashlib.sha256(str(row['sample_id']).encode()).hexdigest()[:24]+'.png')
            square.save(target)
            with Image.open(target) as saved:
                if saved.mode != 'RGB' or saved.size != square.size or saved.tobytes() != square.tobytes():
                    raise ValueError('Saved native pixels mismatch')
            clipped = [max(0, bounds[0]), max(0, bounds[1]), min(image.width, bounds[2]), min(image.height, bounds[3])]
            if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                region = [clipped[0]-bounds[0], clipped[1]-bounds[1], clipped[2]-bounds[0], clipped[3]-bounds[1]]
                if square.crop(region).tobytes() != image.crop(clipped).tobytes():
                    raise ValueError('Source native pixels mismatch')
            center = old['center_xy']
            actual = [(bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2]
            rounding = [actual[i]-center[i] for i in (0, 1)]
            if max(map(abs, rounding)) > .5:
                raise ValueError('Center rounding error exceeds half a pixel')
            tier = old['confidence_tier']
            geometry_review = geometry['geometry_method'] == 'elongated_conservative' or 'visual_center_suspect' in flag_list
            ratio = square.width/old_size[0]
            crop.update(path=str(target), sha256=digest(target), pixel_sha256=pixel_hash(square),
                        integer_bbox_xyxy=bounds, source_integer_bbox_xyxy=bounds,
                        source_image_sha256=image_hash, center_xy=list(center), actual_center_xy=actual,
                        center_rounding_error_xy=rounding, size_px=square.width,
                        old_size_px=old_size, new_size_px=list(square.size), scale_ratio=ratio,
                        old_crop_path=old['path'], old_crop_sha256=old['sha256'],
                        source_bbox_crop_path=old['source_bbox_crop_path'], source_bbox_size_px=bbox_size,
                        padding_ltrb=padding, flags=flag_list, confidence_tier=tier,
                        model_score=old.get('model_score'), model_sha256=old.get('model_sha256'),
                        geometry_status=POLICY['geometry_status'], geometry_acceptance_established=False,
                        geometry_review_required=geometry_review, default_gallery_eligible=not geometry_review,
                        source_pixel_equality_verified=True, resampling='none', **geometry)
            flags.update(flag_list)
            tiers[tier] += 1
            methods[geometry['geometry_method']] += 1
            old_sizes.append(old_size[0]); new_sizes.append(square.width); ratios.append(ratio)
            verified += 1
        if number % 50 == 0 or number == len(chosen):
            print(f'Processed {number}/{len(chosen)} source images; {verified} compact candidates', flush=True)
    # Existing files were only opened for reading. Verify them again to bind the preservation claim.
    if digest(manifest) != source_hash or any(digest(path) != expected for path, expected in preserved_files.items()):
        raise ValueError('Original manifest/crop changed during run')
    if any({k: v for k, v in row.items() if k != 'compact_crop'} != original
           for row, original in zip(result['samples'], source['samples'])):
        raise ValueError('Original row metadata changed')
    scope = sum(len(groups[p]) for p in chosen)
    result['compact_policy'] = POLICY
    result['compact_provenance'] = dict(parent_manifest_path=str(manifest), parent_manifest_sha256=source_hash,
                                        existing_model_centers_reused=True, detector_inference_images=0,
                                        detections_sha256=source['square_provenance']['detections_sha256'],
                                        visual_flags_path=str(Path(visual_flags).resolve()) if visual_flags else None,
                                        visual_flags_sha256=digest(visual_flags) if visual_flags else None,
                                        scope_images=len(chosen), scope_samples=scope, limit_images=limit_images)
    report = dict(version=POLICY['version'], total_input_samples=len(result['samples']), total_input_images=len(groups),
                  scope_images=len(chosen), scope_samples=scope, out_of_scope_samples=len(result['samples'])-scope,
                  statuses=dict(statuses), matched=statuses['matched'], flags=dict(flags), confidence_tiers=dict(tiers),
                  geometry_methods=dict(methods),
                  geometry_review_required=sum(r['compact_crop'].get('geometry_review_required', False) for r in result['samples']),
                  default_gallery_candidates=sum(r['compact_crop'].get('default_gallery_eligible', False) and r['compact_crop'].get('confidence_tier') == 'high_confidence_candidate' for r in result['samples']),
                  old_size_px=distribution(old_sizes), new_size_px=distribution(new_sizes), scale_ratio=distribution(ratios),
                  source_pixel_equality_verified_count=verified, saved_png_pixel_equality_verified_count=verified,
                  old_crop_dimensions_verified_count=old_verified, old_crop_files_hash_verified=len(preserved_files),
                  old_manifest_hash_verified=True, original_metadata_preserved=True, detector_inference_images=0,
                  existing_center_receipt_verified_count=verified, visual_flagged_samples=len(visual['samples']),
                  label_upgrades=0, training_runs=0, human_confirmation_upgrades=0,
                  geometry_acceptance_established=False, policy=POLICY)
    write(out/'candidate.json', result)
    write(out/'report.json', report)
    gallery(out, result['samples'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit-images', type=int)
    parser.add_argument('--visual-flags', help='Per-sample visual caution flags; does not modify centers or labels')
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
