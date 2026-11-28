"""Reversible public-crop cleaning. Structural acceptance is not identity truth."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .agent_identity_data import LABEL_AGENTS, canonical_class, write_json

POLICY = 'public-identity-clean-1'


def pixel_hash(im):
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0


def clean_manifest(manifest):
    """Check actual pixels; retain every input row and a reason for its allocation."""
    result = copy.deepcopy(manifest)
    rows = result['samples']
    ids = [r['sample_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate sample IDs cannot be cleaned unambiguously')
    if any(r.get('review_state') != 'pending' or r.get('label_source') != 'public_yolo' for r in rows):
        raise ValueError('This cleaner only accepts pending public candidates, not existing reviewed references')
    images = defaultdict(list)
    for r in rows:
        r['cleaning'] = dict(policy=POLICY, status='candidate', reasons=[], warnings=[], duplicate_of=None)
        images[r['image_path']].append(r)

    def mark(r, status, reason):
        c = r['cleaning']
        if reason not in c['reasons']:
            c['reasons'].append(reason)
        rank = {'candidate': 0, 'redundant': 1, 'needs_review': 2, 'quarantined': 3}
        if rank[status] > rank[c['status']]:
            c['status'] = status

    for path, members in sorted(images.items()):
        try:
            raw = Path(path).read_bytes()
            actual_sha = hashlib.sha256(raw).hexdigest()
            with Image.open(path) as opened:
                image = opened.convert('RGB')
            image_hash = pixel_hash(image)
        except (OSError, ValueError):
            for r in members:
                mark(r, 'quarantined', 'source_unreadable')
            continue
        valid = []
        for r in members:
            c = r['cleaning']
            c['warnings'] = ['public_label_unverified', 'orientation_and_native_aspect_unknown']
            if not r.get('series_id'):
                c['warnings'].append('unknown_series_training_candidates_only')
            if actual_sha != r.get('image_sha256') or image_hash != r.get('image_pixel_sha256'):
                mark(r, 'quarantined', 'source_hash_mismatch')
                continue
            box = r.get('bbox_xyxy')
            if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                    or not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height)):
                mark(r, 'quarantined', 'invalid_box')
                continue
            try:
                label = canonical_class(r['original_class_name'])
            except (ValueError, KeyError):
                label = None
            if label not in LABEL_AGENTS or label != r.get('candidate_agent'):
                mark(r, 'quarantined', 'class_mapping_mismatch')
                continue
            crop = image.crop(box)
            if pixel_hash(crop) != r.get('pixel_sha256'):
                mark(r, 'quarantined', 'crop_hash_mismatch')
                continue
            gray = np.asarray(crop.convert('L'))
            w, h = crop.size
            c['quality'] = dict(width=w, height=h, gray_std=float(gray.std()),
                                sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                                gray_range=int(np.ptp(gray)))
            if min(w, h) < 8:
                mark(r, 'needs_review', 'very_small_crop')
            if max(w, h)/min(w, h) > 2:
                mark(r, 'needs_review', 'extreme_aspect_ratio')
            if np.ptp(gray) <= 2:
                mark(r, 'quarantined', 'uniform_crop_not_identity_evidence')
            elif gray.std() < 5:
                mark(r, 'needs_review', 'very_low_contrast')
            if box[0] == 0 or box[1] == 0 or box[2] == image.width or box[3] == image.height:
                mark(r, 'needs_review', 'source_boundary_crop')
            valid.append(r)
        for i, a in enumerate(valid):
            for b in valid[i+1:]:
                overlap = iou(a['bbox_xyxy'], b['bbox_xyxy'])
                if overlap >= .5 and a['candidate_agent'] != b['candidate_agent']:
                    for r in (a, b):
                        mark(r, 'needs_review', 'overlapping_different_labels')

    # A disagreement between identical decoded crops quarantines every version.
    pixels = defaultdict(list)
    for r in rows:
        if 'quality' in r['cleaning']:
            pixels[r['pixel_sha256']].append(r)
    for peers in pixels.values():
        if len({r['candidate_agent'] for r in peers}) > 1:
            for r in peers:
                mark(r, 'quarantined', 'identical_pixels_conflicting_labels')
                r['cleaning']['conflict_ids'] = sorted(p['sample_id'] for p in peers if p is not r)

    # Pick one whole-frame representative, keeping all players (including mirrors).
    # Unknown-source filenames may collide; never collapse those by frame number.
    parents = defaultdict(dict)
    for path, members in images.items():
        r = members[0]
        if r.get('parent_frame') and not r['source_id'].endswith(':unknown-source'):
            parents[(r['source_id'], r['parent_frame'])][path] = members
    selected_frames = []
    for (source, parent), versions in sorted(parents.items()):
        if len(versions) < 2:
            continue
        signatures = {tuple(sorted(r['original_class_name'] for r in members)) for members in versions.values()}
        if len(signatures) != 1:
            for members in versions.values():
                for r in members:
                    mark(r, 'needs_review', 'parent_annotation_disagreement')
            continue
        def quality(path):
            members = versions[path]
            eligible = sum(r['cleaning']['status'] == 'candidate' for r in members)
            scores = [r['cleaning'].get('quality', {}).get('sharpness', 0) for r in members]
            return (-eligible, -float(np.median(scores)), path)
        keep = min(versions, key=quality)
        selected_frames.append(dict(source_id=source, parent_frame=parent, selected=keep, alternatives=sorted(p for p in versions if p != keep)))
        for path, members in versions.items():
            if path != keep:
                for r in members:
                    # Known hard problems keep their quarantine; no review needed for discarded copies.
                    if r['cleaning']['status'] != 'quarantined':
                        r['cleaning']['status'] = 'redundant'
                    r['cleaning']['reasons'].append('alternate_parent_frame_version')
                    r['cleaning']['representative_image'] = keep
    # Exact duplicate elimination after parent selection avoids removing every representative.
    for peers in pixels.values():
        candidates = sorted((r for r in peers if r['cleaning']['status'] in ('candidate', 'needs_review')),
                            key=lambda r: (r['cleaning']['status'] != 'candidate', r['sample_id']))
        if candidates:
            for r in candidates[1:]:
                r['cleaning'].update(status='redundant', duplicate_of=candidates[0]['sample_id'])
                r['cleaning']['reasons'].append('identical_crop_same_label')
    result['cleaning_policy'] = dict(version=POLICY, label_confirmation=False,
        parent_selection='known filename family + same class multiset; best candidate count then median sharpness',
        native_geometry_recovered=False, original_files_modified=False)
    return result, selected_frames


def gallery(manifest, out):
    """Browse every retained/review crop at native aspect, with original context."""
    (out/'media').mkdir()
    entries = []
    groups = defaultdict(list)
    for r in manifest['samples']:
        if r['cleaning']['status'] != 'redundant' and 'quality' in r['cleaning']:
            groups[r['image_path']].append(r)
    for path, rows in sorted(groups.items()):
        with Image.open(path) as source:
            source = source.convert('RGB')
            for r in rows:
                source.crop(r['bbox_xyxy']).save(out/'media'/f"{r['sample_id']}.png")
                entries.append(dict(id=r['sample_id'], agent=r['candidate_agent'], status=r['cleaning']['status'],
                    reasons=r['cleaning']['reasons'], source=r['source_id'], box=r['bbox_xyxy'],
                    image=Path(path).resolve().as_uri()))
    page = '''<!doctype html><meta charset="utf-8"><title>头像数据清洗结果</title>
<style>body{font:16px system-ui;margin:20px;background:#eef1f5}header{position:sticky;top:0;background:white;padding:14px;z-index:2}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}article{padding:12px;background:white;overflow-wrap:anywhere}img{width:128px;height:128px;object-fit:contain}canvas{width:100%;height:auto}select,button{margin:6px;padding:6px}small{color:#555}</style>
<header><b>头像数据清洗结果</b>：仅完成结构清洗；公开身份标签仍未核验。图像保持原比例，尚非规范圆心裁剪。<br>
<select id="status"><option value="candidate">保留候选</option><option value="needs_review">优先复查</option><option value="quarantined">隔离</option><option value="">全部可展示</option></select>
<select id="agent"><option value="">全部特工</option></select><button id="prev">上一页</button><button id="next">下一页</button><span id="count"></span></header><main id="main"></main>
<script>const rows=DATA;let page=0;const status=document.querySelector('#status'),agent=document.querySelector('#agent'),main=document.querySelector('#main');
for(const x of [...new Set(rows.map(r=>r.agent))].sort()){const o=new Option(x,x);agent.add(o)}
function render(){const values=rows.filter(r=>(!status.value||r.status===status.value)&&(!agent.value||r.agent===agent.value));page=Math.min(page,Math.max(0,Math.ceil(values.length/40)-1));main.replaceChildren();document.querySelector('#count').textContent=`${values.length}项 / 第${page+1}页`;
for(const r of values.slice(page*40,page*40+40)){const a=document.createElement('article');const title=document.createElement('b');title.textContent=r.agent+' / '+r.status;a.append(title,document.createElement('br'));const img=new Image();img.src='media/'+r.id+'.png';img.loading='lazy';a.append(img);const text=document.createElement('p');text.textContent=r.source+' '+r.id+' '+r.reasons.join(', ');a.append(text);const d=document.createElement('details'),s=document.createElement('summary');s.textContent='原图与原框';d.append(s);d.ontoggle=()=>{if(!d.open||d.dataset.loaded)return;d.dataset.loaded='1';const c=document.createElement('canvas'),im=new Image();im.onload=()=>{c.width=im.width;c.height=im.height;const ctx=c.getContext('2d');ctx.drawImage(im,0,0);ctx.strokeStyle='red';ctx.lineWidth=2;const [x,y,x2,y2]=r.box;ctx.strokeRect(x,y,x2-x,y2-y)};im.src=r.image;d.append(c)};a.append(d);main.append(a)}}
status.onchange=agent.onchange=()=>{page=0;render()};document.querySelector('#prev').onclick=()=>{page=Math.max(0,page-1);render()};document.querySelector('#next').onclick=()=>{page++;render()};render();</script>'''
    (out/'index.html').write_text(page.replace('DATA', json.dumps(entries, ensure_ascii=False).replace('</', '<\\/')), encoding='utf-8')


def run(manifest_path, out, visual_review=None):
    source = Path(manifest_path)
    original = source.read_bytes()
    result, selected = clean_manifest(json.loads(original))
    if visual_review:
        visual_bytes = Path(visual_review).read_bytes()
        evidence = [json.loads(line) for line in visual_bytes.decode('utf-8').splitlines() if line.strip()]
        rows_by_id = {r['sample_id']: r for r in result['samples']}
        for item in evidence:
            r = rows_by_id[item['sample_id']]
            if any(r[k] != item[k] for k in ('image_path', 'bbox_xyxy', 'candidate_agent')):
                raise ValueError('Visual evidence does not match original candidate')
            flags = item['machine_visual_flags']
            r['cleaning']['assistant_visual_flags'] = flags
            if flags:
                r['cleaning']['reasons'].extend('assistant_visual:'+flag for flag in flags)
                if r['cleaning']['status'] == 'candidate':
                    r['cleaning']['status'] = 'needs_review'
        result['visual_evidence_sha256'] = hashlib.sha256(visual_bytes).hexdigest()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result['parent_manifest_sha256'] = hashlib.sha256(original).hexdigest()
    counts = Counter(r['cleaning']['status'] for r in result['samples'])
    reasons = Counter(reason for r in result['samples'] for reason in r['cleaning']['reasons'])
    matrix = {agent: dict(Counter(r['cleaning']['status'] for r in result['samples'] if r['candidate_agent'] == agent)) for agent in LABEL_AGENTS}
    report = dict(policy=POLICY, total=len(result['samples']), statuses=dict(counts), reasons=dict(reasons),
                  classes=matrix, selected_parent_groups=len(selected), human_labels_created=0,
                  training_started=False, source_manifest_unchanged=hashlib.sha256(source.read_bytes()).hexdigest() == result['parent_manifest_sha256'])
    write_json(out/'manifest.json', result)
    for status in ('candidate', 'needs_review', 'quarantined', 'redundant'):
        partition = {**result, 'samples': [r for r in result['samples'] if r['cleaning']['status'] == status]}
        write_json(out/f'{status}.json', partition)
    write_json(out/'selected-frames.json', selected)
    write_json(out/'report.json', report)
    gallery(result, out)
    lines = ['# 头像数据清洗结果', '', '原图、原标注和既有人审记录均保留。本轮没有创建人工标签或启动训练。', '',
             f"公开候选输入 {report['total']} 条。", '', '| 分区 | 条数 | 含义 |', '|---|---:|---|']
    for status, meaning in [('candidate', '结构检查通过，身份及方向仍待核验'), ('needs_review', '尺寸、重叠、标签或视觉问题需复查'),
                            ('quarantined', '像素身份冲突或明确无效证据，隔离'), ('redundant', '重复或同父帧增强版本，保留溯源但不重复采样')]:
        lines.append(f"| {status} | {counts[status]} | {meaning} |")
    lines += ['', '[浏览清洗结果](index.html)', '', '按整张父帧选择代表，保留同图全部头像；不按特工合并敌我实例。未知来源帧号不作为自动去重依据。',
              '公开原split不作为独立测试划分；640拉伸、增强方向未知未被恢复。Veto/Miks缺失不由猜测补齐。',
              'candidate.json是清洗后的候选，不是已确认训练集。manifest.json保留所有输入和逐项原因，redundant.json可用于撤销代表选择。']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--visual-review')
    args = parser.parse_args()
    report = run(args.manifest, args.out, args.visual_review)
    print(json.dumps({k: report[k] for k in ('total', 'statuses', 'reasons', 'selected_parent_groups')}))
