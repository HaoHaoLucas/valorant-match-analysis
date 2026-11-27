"""Offline, RIB-guided avatar preannotations; human review is the training gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import html
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

from . import store
from .alignment import map_time, segments_from
from .smoke_dataset import read, sha256
from .smoke_body_review import validate_record as validate_boxes

VERSION = 'rib-player-review-1'
ROOT = store.ROOT / 'yolo/player-icons-rib'
RIB_ROOT = ROOT / 'rib-only'
SEQUENCES = store.ROOT / 'yolo/omen-sequences'
MODEL = store.ROOT / 'yolo/player-icons-public/v7/candidate-model.json'
FINETUNE_ACTIVE = store.ROOT / 'yolo/player-icons-finetune/active.json'
QUOTAS = {'270-m1': 60, '274-m1': 30, '274-m2': 30}


def projected_players(ctx, action_ms, calibration, crop, width, height):
    """Nearest live snapshot only. Projection is a cue, never a detection box."""
    from .attribution_features import inverse_points
    from src.team_analysis.minimap import rib_to_broadcast_plot
    if action_ms is None:
        return []
    alive = {}
    for event in sorted(ctx['life_states'], key=lambda e: e['action_ms']):
        if event['action_ms'] <= action_ms:
            alive[event['player_id']] = event['alive']
    result = []
    for player in ctx['players']:
        pid = player['player_id']
        if alive.get(pid) is not True:
            continue
        candidates = [p for p in ctx['positions'] if p['player_id'] == pid
                      and abs(p['action_ms'] - action_ms) <= 600
                      and p['valid_until_ms'] > action_ms]
        if not candidates:
            continue
        p = min(candidates, key=lambda p: abs(p['action_ms'] - action_ms))
        plot = rib_to_broadcast_plot(p['x'], p['y'], ctx['geometry']['bounds'], ctx['map_name'])
        px, py = inverse_points([plot], calibration)[0]
        # Calibration maps full-frame pixels. Existing PNGs retain their ORIGINAL crop.
        x, y = float(px) - crop[0], float(py) - crop[1]
        if not (0 <= x < width and 0 <= y < height):
            continue
        result.append(dict(player, pixel=[x, y], snapshot_action_ms=p['action_ms'],
                           snapshot_delta_ms=p['action_ms'] - action_ms,
                           rib_xy=[p['x'], p['y']], observed=False))
    return result


def proposals(predictions, cues):
    """Keep all visual boxes; rank spatial identity candidates without assigning them."""
    output = []
    for pred in predictions:
        x1, y1, x2, y2 = pred['box']
        center = [(x1+x2)/2, (y1+y2)/2]
        candidates = []
        for cue in cues:
            distance = math.dist(center, cue['pixel'])
            if distance <= 24:
                candidates.append(dict(player_id=cue['player_id'], distance_px=distance,
                                       snapshot_delta_ms=cue['snapshot_delta_ms']))
        candidates.sort(key=lambda c: (c['distance_px'], c['player_id']))
        output.append(dict(pred, class_name='player_icon', occlusion='unknown',
                           instance_id='', player_id=None, agent=None, team=None,
                           identity_reviewed=False, identity_candidates=candidates,
                           proposal_method='local_yolo_with_rib_guidance_unreviewed'))
    return output


def rib_proposals(cues, width, height, box_size=22):
    """Estimated boxes centred on RIB coordinates, with no visual-model input."""
    if not math.isfinite(box_size) or not 1 <= box_size <= 100:
        raise ValueError('RIB box size must be 1..100 native pixels')
    if width < box_size or height < box_size:
        raise ValueError('Source image is smaller than the fixed RIB box size')
    result = []
    for cue in cues:
        x, y = cue['pixel']
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError('RIB cue outside source image')
        radius = box_size / 2
        center_x = min(max(x, radius), width-radius)
        center_y = min(max(y, radius), height-radius)
        box = [center_x-radius, center_y-radius,
               center_x+radius, center_y+radius]
        result.append(dict(box=box, class_name='player_icon', occlusion='unknown',
                           instance_id='', player_id=None, agent=None, team=None,
                           identity_reviewed=False, rib_player_id=cue['player_id'],
                           box_size_estimated=True, initial_box_size_px=box_size,
                           identity_candidates=[dict(player_id=cue['player_id'],
                               distance_px=math.dist([(box[0]+box[2])/2, (box[1]+box[3])/2], [x,y]),
                               snapshot_delta_ms=cue['snapshot_delta_ms'])],
                           proposal_method='rib_projected_box_unreviewed'))
    return result


def prepare_rib(root=RIB_ROOT, source_root=ROOT, box_size=22):
    """Reuse frozen source frames and RIB projections, discard ALL YOLO proposals."""
    if root.resolve() == source_root.resolve():
        raise ValueError('RIB-only packets require a separate root to preserve existing reviews')
    source = read(source_root/'proposals.json')
    selection = read(source_root/'selection.json')
    if not source or not selection:
        raise ValueError('Missing frozen source frames and RIB projections')
    rows = []
    for original in source['rows']:
        if sha256(Path(original['image_path'])) != original['image_sha256']:
            raise ValueError('Source pixels changed')
        row = json.loads(json.dumps(original))
        row['annotations'] = rib_proposals(row['rib_cues'], row['width'], row['height'], box_size)
        row.update(initial_status='positive' if row['annotations'] else 'uncertain',
                   initial_note='', base_revision=None,
                   review_hint='绿色框直接以 RIB 投影位置为中心生成。尺寸为估计；请调整边界、删除不可见人物的框，缺快照时手工补框。')
        row.pop('initial_review', None)
        rows.append(row)
    # Original alignment/calibration and source hashes stay frozen. No model dependency.
    manifest = {k:v for k,v in selection.items() if k != 'model_sha256'}
    manifest.update(initial_box_source='rib', box_size_px=box_size,
                    rib_projection_sha256=store.digest([
                        dict(id=r['id'], cues=r['rib_cues'], players=r['players'],
                             action_ms=r['action_ms'], alignment_error_ms=r['alignment_error_ms'])
                        for r in rows]), yolo_used=False)
    old = read(root/'selection.json')
    if old and old != manifest:
        raise ValueError('Frozen RIB inputs changed; use a new --root')
    store.atomic_json(root/'selection.json', manifest)
    store.atomic_json(root/'proposals.json', dict(version=VERSION, initial_box_source='rib',
                                                box_size_px=box_size, rows=rows))
    return write_pages(root)


def choose_frames(rows, quotas, sealed):
    """Deterministic round-balanced selection, no predictions used for selection."""
    chosen, skipped, hashes = [], Counter(), set()
    for mid, quota in quotas.items():
        pools = defaultdict(list)
        for row in rows:
            if row['map_id'] != mid:
                continue
            if (mid, row['round_num']) in sealed:
                skipped['reserved_window'] += 1
            elif not row.get('source_covered') or row.get('action_ms') is None:
                skipped['unreadable_or_unaligned'] += 1
            else:
                pools[row['round_num']].append(row)
        # Spread frames within each round before taking further frames from that round.
        for number, pool in pools.items():
            ordered = sorted(pool, key=lambda r: r['video_ms'])
            spread = []
            while ordered:
                if not spread:
                    pick = ordered[0]
                else:
                    pick = max(ordered, key=lambda r: min(abs(r['video_ms']-p['video_ms']) for p in spread))
                ordered.remove(pick)
                if all(abs(pick['video_ms']-p['video_ms']) >= 2000 for p in spread):
                    spread.append(pick)
            pools[number] = spread
        count = 0
        while count < quota and any(pools.values()):
            for number in sorted(pools):
                if not pools[number] or count >= quota:
                    continue
                row = pools[number].pop(0)
                if row['image_sha256'] in hashes:
                    skipped['duplicate_pixels'] += 1
                    continue
                hashes.add(row['image_sha256'])
                chosen.append(row)
                count += 1
    # Existing series/video splits must remain disjoint.
    for field in ('series_id', 'source_video_id'):
        assignments = defaultdict(set)
        for row in chosen:
            assignments[row[field]].add(row['split'])
        if any(len(s) != 1 for s in assignments.values()):
            raise ValueError(f'{field} crosses dataset splits')
    if any(r['split'] not in ('train', 'val') for r in chosen):
        raise ValueError('Only development splits admitted')
    return sorted(chosen, key=lambda r: (r['map_id'], r['round_num'], r['video_ms'])), dict(skipped)


def prepare(root=ROOT, sequences=SEQUENCES, base=store.ROOT, model_path=MODEL):
    from .replay import context, load_replay, REPO
    from ultralytics import YOLO
    meta = read(model_path)
    if sha256(Path(meta['weights'])) != meta['model_sha256']:
        raise ValueError('Model weights changed')
    selection = read(sequences/'selection.json')
    windows = read(base/'yolo/circle-trial/windows.json')
    sealed = {(w['map_id'], w['round_num']) for w in windows['windows']}
    sources, receipts = [], {}
    for clip in selection['clips']:
        value = read(sequences/'clips'/clip['id']/'frames.json')
        if value:
            receipts[clip['id']] = value
            sources.extend(value['images'])
    selected, skipped = choose_frames(sources, QUOTAS, sealed)
    if not selected:
        raise ValueError('No eligible development frames')
    contexts, inputs, transforms = {}, {}, {}
    for row in selected:
        key = (row['map_id'], row['round_num'])
        if key in contexts:
            continue
        mid, number = key
        cfg = read(base/'configs'/f'{mid}.json')
        rnd = next(r for r in cfg['rounds'] if r['round_num'] == number)
        payload, _ = store.load(mid, number, base)
        alignment = payload['alignment'] if payload else rnd['segments']
        ctx = context(mid, number)
        catalog, _ = load_replay(mid)
        replay_path = REPO/'exports/vct_2026'/catalog['rel_path']
        contexts[key] = (ctx, cfg, segments_from(alignment))
        transforms[mid] = cfg['minimap']
        inputs[f'{mid}-r{number}'] = dict(
            context_sha256=store.digest(ctx), replay_sha256=sha256(replay_path),
            config_sha256=sha256(base/'configs'/f'{mid}.json'),
            alignment=alignment)
    manifest = dict(version=VERSION, model_sha256=meta['model_sha256'],
                    selection_sha256=sha256(sequences/'selection.json'),
                    reserved_windows_sha256=sha256(base/'yolo/circle-trial/windows.json'),
                    inputs=inputs, calibration=transforms, quotas=QUOTAS, skipped=skipped,
                    source_root=str(sequences.resolve()), split_policy='existing series and video splits',
                    images=[{k: r[k] for k in ('id', 'image', 'image_sha256', 'map_id',
                        'round_num', 'split', 'series_id', 'source_video_id', 'video_ms', 'crop')} for r in selected],
                    prediction_exposed=True, final_holdout=False)
    root.mkdir(parents=True, exist_ok=True)
    old = read(root/'selection.json')
    if old and old != manifest:
        raise ValueError('Frozen inputs changed; use a new --root to preserve human reviews')
    store.atomic_json(root/'selection.json', manifest)
    model = YOLO(meta['weights'])
    if list(model.names.values()) != meta['classes']:
        raise ValueError('Model class declaration mismatch')
    prepared = []
    for number, source in enumerate(selected):
        image = sequences/source['image']
        if sha256(image) != source['image_sha256']:
            raise ValueError('Source pixels changed')
        ctx, cfg, segments = contexts[source['map_id'], source['round_num']]
        mapped = map_time(segments, source['video_ms'])
        action = mapped[0] if mapped else None
        cues = projected_players(ctx, action, cfg['minimap'], source['crop'], source['width'], source['height'])
        clip = receipts[source['sequence_id']]['clip']
        signature = store.digest([VERSION, store.digest(manifest), source['image_sha256']])
        cache_path = root/'predictions'/f'{source["id"]}.json'
        cached = read(cache_path)
        if cached and cached['signature'] == signature:
            visual = cached['predictions']
        else:
            # Suppress only near-identical boxes. Adjacent/partially overlapping avatars survive.
            result = model.predict(str(image), imgsz=640, conf=.20, iou=.85,
                                   agnostic_nms=True, device=0, verbose=False)[0]
            visual = [dict(box=b.xyxy[0].tolist(), score=float(b.conf[0]),
                           raw_class=model.names[int(b.cls[0])]) for b in result.boxes]
            store.atomic_json(cache_path, dict(signature=signature, predictions=visual))
        row = {k: source[k] for k in ('id', 'image', 'image_sha256', 'map_id', 'round_num',
            'split', 'series_id', 'source_video_id', 'video_ms', 'crop', 'width', 'height', 'asset_id', 'sequence_id')}
        row.update(image_path=str(image.resolve()), players=ctx['players'], rib_cues=cues,
                   action_ms=action, alignment_error_ms=mapped[1] if mapped else None,
                   calibration_status=cfg['minimap'].get('status', 'unknown'),
                   source_covered=bool(source['source_covered'] and mapped),
                   annotations=proposals(visual, cues), initial_status='positive' if visual else 'uncertain',
                   initial_note='', base_revision=None,
                   clip_path=str((sequences/'clips'/source['sequence_id']/'preview.mp4').resolve()),
                   clip={**clip, 'anchor_s': source['video_ms']/1000-clip['source_start_s']},
                   review_hint='检查整张图的可见头像，补漏框、删错框。蓝色十字仅为 RIB 位置提示；未知身份可以留空。')
        prepared.append(row)
        if number % 20 == 0:
            print(f'Prepared {number+1}/{len(selected)}', flush=True)
    store.atomic_json(root/'proposals.json', dict(version=VERSION, rows=prepared))
    return write_pages(root, base)


def active_model_assistance(root=ROOT):
    """Return validated display-only model hints; packet contents are unchanged."""
    active = read(FINETUNE_ACTIVE)
    if not active or active.get('status') != 'enabled':
        return None
    path = Path(active.get('assistance_path', ''))
    if not path.is_file() or sha256(path) != active.get('assistance_sha256'):
        raise ValueError('Active model assistance digest changed')
    data = read(path)
    if (not data or data.get('version') != 'player-icon-model-assistance-1'
            or data.get('model_sha256') != active.get('model_sha256')):
        raise ValueError('Active model assistance is invalid')
    if data.get('protocol') == 'circle-center-v2' and data.get('gate', {}).get('passed') is not True:
        raise ValueError('Active circle-center-v2 assistance did not pass its gate')
    if Path(data.get('batch_root', '')).resolve() != Path(root).resolve():
        # Pages for other/local disposable roots must remain ring-only.
        return None
    if data.get('selection_sha256') != sha256(Path(root)/'selection.json'):
        raise ValueError('Active model assistance selection changed')
    if data.get('proposals_sha256') != sha256(Path(root)/'proposals.json'):
        raise ValueError('Active model assistance proposals changed')
    current_ring = Path(root)/'visual-assistance.json'
    expected_ring = sha256(current_ring) if current_ring.is_file() else None
    if data.get('ring_assistance_sha256') != expected_ring:
        raise ValueError('Active model assistance ring context changed')
    data = json.loads(json.dumps(data))
    data['sha256'] = active.get('assistance_sha256')
    return data


def write_pages(root=ROOT, base=store.ROOT):
    template = Path(__file__).with_name('smoke_body_review.html').read_text(encoding='utf-8')
    extension = Path(__file__).with_suffix('.js').read_text(encoding='utf-8')
    # Reuse the reviewed editing/backup canvas; the extension only affects these generated pages.
    template = template.replace('\nload(0);', '\n'+extension+'\nload(0);')
    template = template.replace('烟体', '头像').replace('烟框', '头像框').replace('无烟', '无头像').replace('有烟', '有头像')
    pages = []
    data = read(root/'proposals.json')
    from .player_icon_refinement import load_verified
    visual_hints = load_verified(root)
    model_hints = active_model_assistance(root)
    rib_only = data.get('initial_box_source') in ('rib', 'rib_snapshot')
    for mid in QUOTAS:
        rows = [r for r in data['rows'] if r['map_id'] == mid]
        for offset in range(0, len(rows), 30):
            batch = json.loads(json.dumps(rows[offset:offset+30]))
            split = batch[0]['split']
            prior = (read(root/f'{split}-human-reviews.json') or {}).get('rows', {})
            for row in batch:
                previous = prior.get(row['id'])
                if previous:
                    if previous['image_sha256'] != row['image_sha256']:
                        raise ValueError('Human-reviewed source pixels changed')
                    row.update(initial_review=previous, annotations=previous['annotations'],
                               initial_note=previous['note'], base_revision=store.digest(previous))
            packet = dict(version=VERSION, review_mode='player_icon', review_split=split, images=batch,
                          selection_sha256=sha256(root/'selection.json'))
            if rib_only:
                packet.update(initial_box_source='rib', box_size_px=data['box_size_px'],
                              interpolation_policy=data.get('interpolation_policy'))
            pid = store.digest(packet); packet['packet_id'] = pid
            directory = root/'review-packets'/pid[:20]
            store.atomic_json(directory/'packet.json', packet)
            display = json.loads(json.dumps(packet))
            if visual_hints:
                # Display-only assistance keeps the frozen packet ID/localStorage key.
                display['visual_hints'] = visual_hints
            if model_hints:
                # A second display-only sidecar; the frozen packet and its ID stay unchanged.
                display['model_assistance'] = model_hints
            for row in display['images']:
                def relative(path):
                    return quote(Path(os.path.relpath(path, directory)).as_posix(), safe='/.-')
                row['image_url'] = relative(row['image_path'])
                row['clip_url'] = relative(row['clip_path'])
                row['source_url'] = relative(store.asset_path(row['asset_id'], base))
            scope = f'{mid} · '+('训练' if split == 'train' else '开发验证，不进入训练')
            page = directory/'review.html'
            page.write_text(template.replace('__REVIEW_SCOPE__', scope).replace('__PACKET_JSON__',
                json.dumps(display, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')
            pages.append(dict(map_id=mid, split=split, frames=len(batch), packet_id=pid,
                              page=str(page.resolve())))
    summary = dict(version=VERSION, pages=pages, frames=sum(p['frames'] for p in pages),
                   initial_box_source='rib' if rib_only else 'yolo',
                   annotation_boxes=sum(len(r['annotations']) for r in data['rows']),
                   visual_boxes=0 if rib_only else sum(len(r['annotations']) for r in data['rows']),
                   rib_boxes=sum(len(r['annotations']) for r in data['rows']) if rib_only else 0,
                   rib_cues=sum(len(r['rib_cues']) for r in data['rows']),
                   model_assistance_enabled=bool(model_hints),
                   model_adjustments=sum(len(row.get('annotations', []))
                                         for row in (model_hints or {}).get('rows', {}).values()),
                   model_missing=sum(len(row.get('missing', []))
                                     for row in (model_hints or {}).get('rows', {}).values()),
                   training_ready=False, identities_are_candidates=True)
    store.atomic_json(root/'packets.json', summary)
    links = ''.join(f'<li><a href="{Path(os.path.relpath(p["page"],root)).as_posix()}">'
                    f'{html.escape(p["map_id"])} · {"训练" if p["split"]=="train" else "开发验证"}'
                    f' · {p["frames"]} 张（第 {i+1} 批）</a></li>' for i,p in enumerate(pages))
    interpolation_note = ''
    if data.get('interpolation_policy'):
        policy = data['interpolation_policy']
        interpolation_note = (f'仅当前后快照间隔不超过 {policy["max_bracket_gap_ms"]:g}ms、'
                              f'位移不超过 {policy["max_snapshot_displacement_units"]:g} 单位时插值；'
                              f'否则只回退到 {policy["nearest_snapshot_fallback_ms"]:g}ms 内的真实快照，不外推。')
    explanation = (f'绿色框由 RIB 位置预填，默认 {data["box_size_px"]}×{data["box_size_px"]} 原生像素，'
                   '不使用 YOLO 预测。蓝色十字是 RIB 投影位置或符合门槛时的前后快照插值位置。'
                   f'{interpolation_note}框的位置、大小和可见性仍需核验。'
                   if rib_only else '绿色框是视觉初标，蓝色十字是 RIB 位置提示，都需要核验。')
    if visual_hints:
        explanation += (f'已启用局部圆心辅助：{visual_hints["summary"].get("adjusted", 0)} 个清晰头像有微调建议。'
                        '未开始的画面自动使用建议；已有草稿保持原样，可逐框采用或撤回。'
                        '支持局部放大点击圆心和方向键微调；单类头像训练无需逐个确认姓名。')
    if model_hints:
        explanation += (f'单类微调模型已作为附加建议启用：{len(model_hints.get("rows", {}))} 张有 RIB 框微调或漏标候选。'
                        '新建议只预填未开始的画面；已有草稿、人工修正和已确认记录保持原位。'
                        '模型建议仍需逐框核验，圆环建议优先，冲突处保留圆环建议。')
    scope_note = ('本批按 RIB 快照反向抽取，仅用于训练补充；封存回合仍保持封存。'
                  if data.get('version') == 'rib-snapshot-training-1' else
                  '本轮复用三张地图已有的 Omen 事件附近原生截图；属于开发样本，不代表完整录像或独立最终验收。')
    (root/'review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>RIB 引导头像核验</title>'
        '<style>body{background:#101923;color:#e7eef7;font:17px/1.8 system-ui;max-width:900px;margin:auto;padding:24px}a{color:#79dcca}li{margin:16px 0}</style>'
        f'<h1>RIB 引导头像核验 · {summary["frames"]} 张</h1>'
        '<p>'+explanation+'检查整张图，补漏框、删误框；身份不确定可以留空。'
        '完全不可见的人物不画框。队伍 A/B 是 RIB 队伍，不是画面颜色。</p>'
        '<p>先做第一批。每批 30 张，支持拖动、补框、撤销、视频逐帧和备份恢复。完成后导出 JSON。'
        f'{scope_note}</p>'
        '<ul>'+links+'</ul><p>导出文件经校验导入后才可冻结训练标签。旧烟体标注和模型均保留。</p></html>', encoding='utf-8')
    return summary


def validate_record(record, source, split):
    validate_boxes(record, source, split)
    if not source['source_covered'] and record['status'] != 'uncertain':
        raise ValueError('Unavailable source must remain uncertain')
    roster = {p['player_id']: p for p in source['players']}
    used = set()
    annotation_ids = [a.get('annotation_id') for a in record['annotations'] if 'annotation_id' in a]
    if (any(not isinstance(value, str) or not value or len(value) > 240 for value in annotation_ids)
            or len(set(annotation_ids)) != len(annotation_ids)):
        raise ValueError('Invalid or duplicate annotation ID')
    required_conflicts = {f"{row.get('player_id')}:{row['reason']}"
                          for row in source.get('prefill_conflicts', [])}
    resolved_conflicts = record.get('resolved_prefill_conflicts', [])
    if (not isinstance(resolved_conflicts, list)
            or any(not isinstance(value, str) for value in resolved_conflicts)
            or len(set(resolved_conflicts)) != len(resolved_conflicts)
            or set(resolved_conflicts) - required_conflicts):
        raise ValueError('Invalid RIB prefill conflict acknowledgements')
    if record.get('status') != 'uncertain' and required_conflicts - set(resolved_conflicts):
        raise ValueError('Review each RIB prefill conflict before confirming this frame')
    for a in record['annotations']:
        if a.get('class_name') != 'player_icon' or type(a.get('identity_reviewed')) is not bool:
            raise ValueError('Invalid avatar annotation')
        if record['status'] != 'uncertain' and a['occlusion'] == 'unknown':
            raise ValueError('Avatar occlusion must be reviewed')
        pid = a.get('player_id')
        if pid is None:
            if a.get('agent') is not None or a.get('team') is not None or a['identity_reviewed']:
                raise ValueError('Unknown identity must stay empty')
        elif (pid not in roster or not a['identity_reviewed']
              or a.get('agent') != roster[pid]['agent'] or a.get('team') != roster[pid]['team']):
            raise ValueError('Identity must be explicitly confirmed against roster')
        elif pid in used:
            raise ValueError('Duplicate player identity in one frame')
        used.add(pid) if pid is not None else None


def import_review(path, root=ROOT):
    data = read(path); pid = data.get('packet_id', '')
    if data.get('version') != VERSION or len(pid) != 64 or any(c not in '0123456789abcdef' for c in pid):
        raise ValueError('Invalid avatar review export')
    packet = read(root/'review-packets'/pid[:20]/'packet.json')
    if not packet or store.digest({k:v for k,v in packet.items() if k!='packet_id'}) != pid:
        raise ValueError('Changed packet')
    if sha256(root/'selection.json') != packet['selection_sha256']:
        raise ValueError('Changed selection')
    incoming = data.get('reviews', [])
    if not incoming or len({r['id'] for r in incoming}) != len(incoming):
        raise ValueError('Missing or duplicate reviews')
    sources = {r['id']: r for r in packet['images']}
    split = packet['review_split']
    target = root/f'{split}-human-reviews.json'
    with store.locked(root/'human-review-lock'):
        state = read(target) or dict(version=VERSION, rows={})
        updated = []
        for record in incoming:
            source = sources.get(record['id'])
            if source is None:
                raise ValueError('Frame not in packet')
            validate_record(record, source, split)
            if sha256(Path(source['image_path'])) != source['image_sha256']:
                raise ValueError('Changed source pixels')
            clean = {k: record[k] for k in ('id', 'image_sha256', 'status', 'reviewer', 'reviewer_type',
                     'fully_checked', 'note', 'annotations', 'reviewed_at')}
            if 'review_duration_ms' in record:
                duration = record['review_duration_ms']
                if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                    raise ValueError('Invalid review duration')
                clean['review_duration_ms'] = duration
            if 'review_duration_method' in record:
                if record['review_duration_method'] not in ('active_visible_v1', 'legacy_wall_clock'):
                    raise ValueError('Invalid review duration method')
                clean['review_duration_method'] = record['review_duration_method']
            if 'resolved_prefill_conflicts' in record:
                clean['resolved_prefill_conflicts'] = list(record['resolved_prefill_conflicts'])
            clean.update(packet_id=pid, prediction_exposed=True)
            old = state['rows'].get(record['id'])
            if old and {k:v for k,v in old.items() if k!='packet_id'} == {k:v for k,v in clean.items() if k!='packet_id'}:
                continue
            if old and datetime.fromisoformat(clean['reviewed_at'].replace('Z','+00:00')) <= datetime.fromisoformat(old['reviewed_at'].replace('Z','+00:00')):
                raise ValueError('Stale review cannot overwrite correction')
            if old and old['packet_id'] != pid and store.digest(old) != source['base_revision']:
                raise ValueError('Conflicting human review; regenerate pages')
            state['rows'][record['id']] = clean; updated.append(record['id'])
        if updated:
            store.atomic_json(root/'human-review-history'/f'{store.digest(data)}.json', data)
            store.atomic_json(target, state)
    return dict(imported=len(updated), reviewed_total=len(state['rows']), split=split)


def freeze(root=ROOT):
    """Build a new single-class YOLO snapshot from complete human-reviewed frames only."""
    import shutil
    data = read(root/'proposals.json')
    rows = []
    for source in data['rows']:
        reviews = (read(root/f'{source["split"]}-human-reviews.json') or {}).get('rows', {})
        record = reviews.get(source['id'])
        if not record or record['status'] == 'uncertain':
            continue
        validate_record(record, source, source['split'])
        if sha256(Path(source['image_path'])) != source['image_sha256']:
            raise ValueError('Changed reviewed pixels')
        rows.append(dict(source=source, review=record))
    if not rows:
        raise ValueError('No complete human-reviewed frames; predictions cannot become labels')
    manifest = dict(version=VERSION, classes=['player_icon'], selection_sha256=sha256(root/'selection.json'), rows=rows)
    destination = root/'snapshots'/store.digest(manifest)[:20]
    frozen = (destination/'manifest.json').exists()
    if frozen:
        if read(destination/'manifest.json') != manifest:
            raise ValueError('Snapshot conflict')
    for item in rows:
        source, record = item['source'], item['review']
        split = source['split']
        image = destination/'images'/split/f'{source["id"]}.png'
        label = destination/'labels'/split/f'{source["id"]}.txt'
        lines = []
        for a in record['annotations']:
            x1,y1,x2,y2 = a['box']; w,h = source['width'], source['height']
            lines.append(f'0 {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
        if frozen:
            if sha256(image) != source['image_sha256'] or label.read_text(encoding='utf-8') != '\n'.join(lines):
                raise ValueError('Frozen snapshot files changed')
        else:
            image.parent.mkdir(parents=True, exist_ok=True); label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source['image_path'], image)
            label.write_text('\n'.join(lines), encoding='utf-8')
    if not frozen:
        (destination/'data.yaml').write_text(f'path: {destination.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [player_icon]\n', encoding='utf-8')
        store.atomic_json(destination/'manifest.json', manifest)
    return dict(snapshot=str(destination.resolve()), frames=len(rows), splits=dict(Counter(r['source']['split'] for r in rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'rib', 'pages', 'import', 'freeze'])
    p.add_argument('path', nargs='?'); p.add_argument('--root', type=Path)
    p.add_argument('--source-root', type=Path, default=ROOT)
    p.add_argument('--box-size', type=float, default=22)
    a = p.parse_args()
    a.root = a.root or (RIB_ROOT if a.command == 'rib' else ROOT)
    if a.command == 'import' and not a.path:
        p.error('Exported review JSON required')
    result = (prepare_rib(a.root, a.source_root, a.box_size) if a.command == 'rib' else
              prepare(a.root) if a.command == 'prepare' else write_pages(a.root) if a.command == 'pages'
              else import_review(Path(a.path), a.root) if a.command == 'import' else freeze(a.root))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
