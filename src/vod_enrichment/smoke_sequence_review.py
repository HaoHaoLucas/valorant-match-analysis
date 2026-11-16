"""Native-PTS Omen sequence review; drafts never become training labels.

Uses the existing body review canvas and append-only review conventions. Public
development windows only; video previews are separate from immutable source PNGs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from fractions import Fraction
import json
import os
from pathlib import Path
import random
from urllib.parse import quote

from . import store
from .smoke_dataset import read, sha256
from .smoke_body_review import validate_record as validate_body_record

ROOT = store.ROOT / 'yolo' / 'omen-sequences'
VERSION = 'omen-sequence-review-1'
CLASSES = ('smoke_body', 'moving_marker', 'player_icon')
PHASES = ('unknown', 'moving', 'stopped', 'expanded', 'occluded', 'reappeared', 'end_unknown')
OFFSETS = (-1000, 0, 500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 10000, 18000)
PILOT = (('270-m1', 2), ('270-m1', 3), ('274-m1', 14), ('274-m2', 16), ('274-m2', 21))


def select_events(candidates, mandatory, targets=None):
    """Deterministic quotas, retaining every baseline event, including unavailable ones."""
    targets = targets or {'train': 40, 'val': 20}
    selected = []
    rng = random.Random(42)
    for split, count in targets.items():
        pool = [c for c in candidates if c['split'] == split]
        initial = [c for c in pool if c['cast_id'] in mandatory]
        rest = [c for c in pool if c['cast_id'] not in mandatory and c['covered']]
        rng.shuffle(rest)
        if len(initial) > count or len(initial) + len(rest) < count:
            raise ValueError(f'Insufficient public {split} events for quota {count}')
        selected.extend(initial + rest[:count-len(initial)])
    if not set(mandatory) <= {c['cast_id'] for c in selected}:
        raise ValueError('Missing mandatory baseline casts')
    return sorted(selected, key=lambda c: (c['split'], c['map_id'], c['round_num'], c['video_ms']))


def prepare_selection(root=ROOT, base=store.ROOT):
    from .replay import context
    splits = read(base/'yolo/splits.json')
    windows = read(base/'yolo/circle-trial/windows.json')
    sealed = {(w['map_id'], w['round_num']) for w in windows['windows']}
    candidates, mandatory = [], set()
    for mid in ('270-m1', '274-m1', '274-m2'):
        cfg = read(base/'configs'/f'{mid}.json')
        split = splits['maps'][mid]['split']
        if split not in ('train', 'val'):
            raise ValueError('Only development sources may be reviewed here')
        for rnd in cfg['rounds']:
            number = rnd['round_num']
            if (mid, number) in sealed:
                continue  # Never open a sealed prediction or payload.
            ctx = context(mid, number)
            payload, _ = store.load(mid, number, base)
            alignment = payload['alignment'] if payload else rnd['segments']
            live = [a for a in alignment if a['kind'] == 'live']
            if not live:
                continue
            for cast in ctx['casts']:
                if cast['ability_id'] != 'dark-cover':
                    continue
                at = cast['action_ms']
                seg = min(live, key=lambda a: max(a['action_start_ms']-at, at-a['action_end_ms'], 0))
                video = seg['video_start_ms'] + (at-seg['action_start_ms']) * (
                    seg['video_end_ms']-seg['video_start_ms']) / (seg['action_end_ms']-seg['action_start_ms'])
                covered = seg['action_start_ms'] <= at < seg['action_end_ms']
                if (mid, number) in PILOT:
                    mandatory.add(cast['id'])
                candidates.append(dict(cast_id=cast['id'], player_id=cast['player_id'],
                    action_ms=at, video_ms=video, covered=covered, alignment=seg,
                    map_id=mid, round_num=number, split=split, asset_id=cfg['video']['asset_id'],
                    crop=cfg['minimap']['rect'], series_id=mid.split('-')[0],
                    source_video_id=cfg['video']['video_id']))
    events = select_events(candidates, mandatory)
    # Union nearby intervals only within the same source round/split/alignment.
    clips = []
    for event in events:
        start = max(0, event['video_ms']-2000)
        end = event['video_ms']+20000
        group = (event['map_id'], event['round_num'], event['split'], event['covered'], store.digest(event['alignment']))
        if clips and tuple(clips[-1]['group']) == group and start <= clips[-1]['end_ms']:
            clip = clips[-1]; clip['end_ms'] = max(end, clip['end_ms']); clip['events'].append(event)
        else:
            clips.append(dict(group=group, start_ms=start, end_ms=end, events=[event]))
    for clip in clips:
        clip['id'] = 'omen-seq-' + store.digest(clip)[:20]
    value = dict(version=VERSION, events=events, clips=clips, seed=42,
                 splits_sha256=sha256(base/'yolo/splits.json'),
                 sealed_windows_sha256=sha256(base/'yolo/circle-trial/windows.json'),
                 keyframe_offsets_ms=OFFSETS, source_only_reference=False)
    path = root/'selection.json'
    if path.exists() and read(path) != json.loads(json.dumps(value)):
        raise ValueError('Frozen sequence selection changed; use a new dataset root')
    store.atomic_json(path, value)
    return value


def proposed_boxes(crop, model, template, ctx, cfg, action_ms):
    """All outputs are unreviewed proposals, including RIB-guided avatar regions."""
    from .omen_flight import candidates
    from .attribution_features import inverse_points
    from src.team_analysis.minimap import rib_to_plot
    h, w = crop.shape[:2]
    result = []

    def add(box, kind, phase='unknown', iid='', method='', score=None):
        x1, y1, x2, y2 = box
        box = [max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2)]
        if box[2] <= box[0] or box[3] <= box[1]:
            return
        result.append(dict(box=box, class_name=kind, phase=phase, instance_id=iid,
            occlusion='unknown', center_readable=False, proposal_method=method, proposal_score=score))

    pred = model.predict(crop, imgsz=640, conf=.20, verbose=False, device=0)[0]
    for box in pred.boxes:
        add(box.xyxy[0].tolist(), 'smoke_body', method='body_yolo_unreviewed', score=float(box.conf[0]))
    for hit in candidates(crop, template):
        add([hit['x']-10, hit['y']-10, hit['x']+10, hit['y']+10], 'moving_marker',
            method='ring_template_unreviewed', score=hit['score'])
    if action_ms is not None:
        # Snapshot proposals are guidance, NOT observed avatar positions or smoke colour evidence.
        nearest = {}
        for p in ctx['positions']:
            pid = p['player_id']; delta = abs(p['action_ms']-action_ms)
            if delta <= 600 and (pid not in nearest or delta < nearest[pid][0]):
                nearest[pid] = (delta, p)
        for pid, (_, p) in nearest.items():
            plot = rib_to_plot(p['x'], p['y'], ctx['geometry']['bounds'], ctx['map_name'])
            px, py = inverse_points([plot], cfg['minimap'])[0]
            px -= cfg['minimap']['rect'][0]; py -= cfg['minimap']['rect'][1]
            add([float(px)-11, float(py)-11, float(px)+11, float(py)+11], 'player_icon',
                iid=f'{ctx["map_id"]}-r{ctx["round_num"]}-player-{pid}', method='rib_snapshot_guidance_unreviewed')
    return result


def export_clip(clip, model, template, root=ROOT, base=store.ROOT):
    import av
    import cv2
    import numpy as np
    from .media import frames
    from .alignment import segments_from, map_time
    from .replay import context
    from .smoke_layout import template as layout_template, check as layout_check
    event = clip['events'][0]
    cfg = read(base/'configs'/f'{event["map_id"]}.json')
    ctx = context(event['map_id'], event['round_num'])
    asset = store.asset_path(event['asset_id'], base)
    folder = root/'clips'/clip['id']; folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/'frames.json'
    signature = store.digest([clip, VERSION, sha256(base/'yolo/body-pilot/body-model.json'),
                              sha256(base/'configs'/f'{event["map_id"]}.json'),
                              asset.stat().st_size, asset.stat().st_mtime_ns])
    if receipt.exists():
        cached = read(receipt)
        if (cached['signature'] == signature and (folder/'preview.mp4').is_file()
                and sha256(folder/'preview.mp4') == cached['clip']['sha256']
                and all((root/r['image']).is_file() and sha256(root/r['image']) == r['image_sha256'] for r in cached['images'])):
            return cached
    requests = sorted({e['video_ms']+offset for e in clip['events'] for offset in OFFSETS
                       if clip['start_ms'] <= e['video_ms']+offset < clip['end_ms']})
    alignment = segments_from([event['alignment']])
    x, y, w, h = event['crop']
    layout = layout_template(ctx['map_name'], cfg['minimap'])
    temporary = folder/'preview.pending.mp4'; rows = []; pts = []; next_key = 0
    with av.open(str(temporary), 'w') as target:
        encoded = target.add_stream('libx264', rate=Fraction(str(cfg['video']['fps'])).limit_denominator(1001))
        encoded.width=w+w%2; encoded.height=h+h%2; encoded.pix_fmt='yuv420p'
        encoded.time_base=Fraction(1, 1000000); encoded.codec_context.time_base=Fraction(1, 1000000)
        encoded.options={'crf':'16','preset':'fast'}
        for timestamp, frame in frames(asset, clip['start_ms'], clip['end_ms'], fps=None):
            crop = frame[y:y+h, x:x+w]
            if crop.shape[:2] != (h, w):
                raise ValueError('Native crop outside source frame')
            pts.append(timestamp)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            vf = av.VideoFrame.from_ndarray(np.pad(rgb, ((0,h%2),(0,w%2),(0,0)), mode='edge'), format='rgb24')
            vf.pts=round(timestamp*1000-pts[0]*1000); vf.time_base=Fraction(1,1000000)
            for packet in encoded.encode(vf): target.mux(packet)
            if next_key >= len(requests) or timestamp < requests[next_key]:
                continue
            while next_key < len(requests) and requests[next_key] <= timestamp: next_key += 1
            iid = f'{clip["id"]}-{round(timestamp*1000)}'
            image = folder/f'{iid}.png'
            if not cv2.imwrite(str(image), crop): raise OSError('Cannot save source PNG')
            mapped = map_time(alignment, timestamp)
            check = layout_check(crop, layout)
            readable = check['coordinate_transform_valid'] and event['covered'] and mapped is not None
            annotations = proposed_boxes(crop, model, template, ctx, cfg, mapped[0] if mapped else None) if readable else []
            rows.append(dict(id=iid, image=image.relative_to(root).as_posix(), image_sha256=sha256(image),
                sequence_id=clip['id'], map_id=event['map_id'], round_num=event['round_num'],
                split=event['split'], series_id=event['series_id'], source_video_id=event['source_video_id'],
                width=w, height=h, video_ms=timestamp, asset_id=event['asset_id'], crop=event['crop'],
                action_ms=mapped[0] if mapped else None, annotations=annotations, temporal_notes=[],
                initial_status='positive' if annotations else 'uncertain', initial_note='',
                review_hint='检查整图所有三类目标。头像框由 RIB 快照提示，可能错位或缺失；亮环初标不代表 Omen 已归属。无地图请选择“不确定”并注明。',
                layout_check=check, source_covered=readable, base_revision=None,
                cast_ids=[e['cast_id'] for e in clip['events']]))
        for packet in encoded.encode(): target.mux(packet)
    if len(pts) < 2 or next_key < len(requests): raise ValueError('Source video did not cover all keyframes')
    with av.open(str(temporary)) as check:
        decoded = [float(f.pts*f.time_base) for f in check.decode(video=0)]
    if len(decoded)!=len(pts) or any(abs(t-(s-pts[0])/1000)>.002 for t,s in zip(decoded,pts)):
        raise ValueError('Preview PTS mismatch')
    os.replace(temporary, folder/'preview.mp4')
    metadata=dict(source_start_s=pts[0]/1000,frame_times=decoded,fps=cfg['video']['fps'],
                  sha256=sha256(folder/'preview.mp4'),preview_only=True)
    value=dict(signature=signature, images=rows, clip=metadata, events=clip['events'])
    store.atomic_json(receipt,value)
    return value


def export(root=ROOT, base=store.ROOT, *, limit=None):
    from ultralytics import YOLO
    from .smoke_yolo import model_metadata
    from .omen_flight import load_template
    selection = prepare_selection(root, base)
    meta = model_metadata(base/'yolo/body-pilot/body-model.json')
    model=YOLO(meta['weights']); template=load_template(base)
    if meta['classes']!=['smoke_body'] or [model.names[i] for i in range(len(model.names))]!=meta['classes']:
        raise ValueError('Sequence prelabels require the declared single smoke-body model')
    prepared=[]
    for clip in selection['clips'][:limit]:
        value=export_clip(clip,model,template,root,base)
        prepared.append((clip,value))
        print(json.dumps(dict(sequence=clip['id'],frames=len(value['images']),casts=len(clip['events'])),ensure_ascii=False),flush=True)
    return write_packets(selection, prepared, root, base)


def write_packets(selection, prepared, root=ROOT, base=store.ROOT):
    """Use the existing canvas; sequence batches never mix train and validation."""
    template=Path(__file__).with_name('smoke_body_review.html').read_text(encoding='utf-8')
    pages=[]
    for split in ('train','val'):
        prior=read(root/f'{split}-human-reviews.json') or {'rows':{}}
        batches=[]; current=[]
        for clip,value in prepared:
            if clip['events'][0]['split']!=split:continue
            if current and sum(len(v['images']) for _,v in current)+len(value['images'])>100:
                batches.append(current);current=[]
            current.append((clip,value))
        if current:batches.append(current)
        for batch in batches:
            rows=[]
            for clip,value in batch:
                for raw in value['images']:
                    row=json.loads(json.dumps(raw)); previous=prior['rows'].get(row['id'])
                    if previous:
                        if previous['image_sha256']!=row['image_sha256']:
                            raise ValueError('Reviewed source pixels changed; resolve the source conflict first')
                        for key in ('annotations','temporal_notes'):row[key]=previous[key]
                        row['base_revision']=store.digest(previous);row['initial_note']=previous['note']
                        row['initial_review']=previous
                    row['clip_path']=str((root/'clips'/clip['id']/'preview.mp4').resolve())
                    row['clip']={**value['clip'],'anchor_s':row['video_ms']/1000-value['clip']['source_start_s']}
                    rows.append(row)
            packet=dict(version=VERSION, review_mode='sequence', review_split=split,
                        selection_sha256=sha256(root/'selection.json'), classes=CLASSES, phases=PHASES, images=rows)
            pid=store.digest(packet);packet['packet_id']=pid
            directory=root/'review-packets'/pid[:20];directory.mkdir(parents=True,exist_ok=True)
            store.atomic_json(directory/'packet.json',packet)
            display=json.loads(json.dumps(packet))
            for row in display['images']:
                relative=lambda p:quote(Path(os.path.relpath(p,directory)).as_posix(),safe='/.-')
                row['image_url']=relative(root/row['image']);row['clip_url']=relative(row['clip_path'])
                row['source_url']=relative(store.asset_path(row['asset_id'],base))
            scope='Omen 连续片段 · '+('训练' if split=='train' else '开发验证（不进入训练）')
            html=template.replace('__REVIEW_SCOPE__',scope).replace('__PACKET_JSON__',json.dumps(display,ensure_ascii=False).replace('<','\\u003c'))
            (directory/'review.html').write_text(html,encoding='utf-8')
            pages.append(dict(split=split,frames=len(rows),sequences=len(batch),
                              events=sum(len(c['events']) for c,v in batch),packet_id=pid,
                              page=str((directory/'review.html').resolve())))
    store.atomic_json(root/'packets.json',dict(version=VERSION,pages=pages,selected_events=len(selection['events']),
                     prepared_events=sum(len(c['events']) for c,v in prepared),training_ready=False))
    links=''.join(f'<li><a href="{Path(os.path.relpath(p["page"],root)).as_posix()}">{"训练" if p["split"]=="train" else "开发验证"} 第 {i+1} 批：{p["events"]} 次施放 / {p["frames"]} 张关键帧</a></li>' for i,p in enumerate(pages))
    (root/'review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Omen 全过程核验</title><style>body{max-width:900px;margin:32px auto;padding:18px;background:#101923;color:#e7eef7;font:17px/1.8 system-ui}a{color:#79dcca}li{margin:12px 0}</style><h1>Omen 全过程：首批连续片段核验</h1><p>先核对亮环、烟体、头像，再用实例 ID 连接同一目标的前后帧。绿色框是待修订初标，不代表已识别正确。</p><p>每张需检查所有可见目标；不确定、无小地图画面不要确认无目标。完全遮挡只记录时序状态，不画不可见框。完成一批后导出 JSON。</p><p>同一回合可复用实例 ID；烟体与它的亮环使用相同 ID。不同施放不能因为落点相同而复用 ID。预测提供的 RIB 信息仅供导航，实例身份仍需看源视频。</p><ul>'+links+'</ul><p>新增标签核验通过后才训练。旧模型、旧标签和人工修正均保留。</p></html>',encoding='utf-8')
    return pages


def validate_record(record, source, split):
    validate_body_record(record,source,split)
    if record['status']!='uncertain' and not source.get('source_covered'):
        raise ValueError('Unaligned/unreadable source must remain uncertain')
    for a in record['annotations']:
        if a.get('class_name') not in CLASSES or a.get('phase') not in PHASES:
            raise ValueError('Invalid sequence class or phase')
        if type(a.get('center_readable')) is not bool:
            raise ValueError('Explicit center readability required')
        if a['phase']=='occluded':
            raise ValueError('Fully occluded objects belong in temporal notes, not detection boxes')
        if record['status']!='uncertain' and (not a.get('instance_id','').strip() or a['occlusion']=='unknown'):
            raise ValueError('Reviewed objects need instance identity and occlusion level')
        if a['class_name']=='smoke_body' and a['phase'] in ('moving','stopped'):
            raise ValueError('Moving/stopped marker is not an expanded smoke body')
        if a['class_name']=='moving_marker' and a['phase']=='expanded':
            raise ValueError('Expanded body must use the smoke body class')
    identified=[(a['class_name'],a.get('instance_id','')) for a in record['annotations'] if a.get('instance_id')]
    if len(identified)!=len(set(identified)):
        raise ValueError('One instance cannot have duplicate boxes of the same class in a frame')
    avatars={iid for kind,iid in identified if kind=='player_icon'}
    smokes={iid for kind,iid in identified if kind!='player_icon'}
    if avatars & smokes:raise ValueError('Player icon and smoke cannot share an instance ID')
    notes=record.get('temporal_notes')
    if not isinstance(notes,list):raise ValueError('Temporal notes must be a list')
    for note in notes:
        if (not isinstance(note,dict) or not isinstance(note.get('instance_id'),str)
                or not note['instance_id'].strip() or note.get('state') not in ('occluded','end_unknown')):
            raise ValueError('Invalid unobserved-instance note')
        if note['state']=='occluded' and note['instance_id'] in {iid for _,iid in identified}:
            raise ValueError('An instance cannot be fully occluded and visibly boxed in the same frame')


def import_review(path, root=ROOT):
    data=read(path);pid=data.get('packet_id','')
    if data.get('version')!=VERSION or len(pid)!=64 or any(c not in '0123456789abcdef' for c in pid):
        raise ValueError('Invalid sequence review export')
    packet=read(root/'review-packets'/pid[:20]/'packet.json')
    if not packet or store.digest({k:v for k,v in packet.items() if k!='packet_id'})!=pid:
        raise ValueError('Changed review packet')
    if packet['selection_sha256']!=sha256(root/'selection.json'):raise ValueError('Changed source selection')
    split=packet['review_split'];sources={r['id']:r for r in packet['images']};incoming=data.get('reviews',[])
    if not incoming or len({r['id'] for r in incoming})!=len(incoming):raise ValueError('Missing or duplicate reviews')
    target=root/f'{split}-human-reviews.json'
    with store.locked(root/'human-review-lock'):
        state=read(target) or {'version':VERSION,'rows':{}};updated=[]
        for record in incoming:
            source=sources.get(record['id'])
            if source is None:raise ValueError('Frame not in packet')
            validate_record(record,source,split)
            if sha256(root/source['image'])!=source['image_sha256']:raise ValueError('Source pixels changed')
            clean={k:record[k] for k in ('id','image_sha256','status','reviewer','reviewer_type','fully_checked','note','annotations','temporal_notes','reviewed_at')}
            clean.update(packet_id=pid,prediction_exposed=True)
            old=state['rows'].get(record['id'])
            if old and {k:v for k,v in old.items() if k!='packet_id'}=={k:v for k,v in clean.items() if k!='packet_id'}:continue
            if old and datetime.fromisoformat(clean['reviewed_at'].replace('Z','+00:00'))<=datetime.fromisoformat(old['reviewed_at'].replace('Z','+00:00')):
                raise ValueError('Stale review cannot overwrite newer review')
            if old and old['packet_id']!=pid and store.digest(old)!=source['base_revision']:
                raise ValueError('Conflicting newer review; export a fresh packet')
            state['rows'][record['id']]=clean;updated.append(record['id'])
        receipt=dict(packet_id=pid,reviews=incoming)
        store.atomic_json(root/'human-review-history'/f'{store.digest(receipt)}.json',receipt)
        store.atomic_json(target,state)
    return dict(imported=len(updated),reviewed_total=len(state['rows']),split=split)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['select','export','import','pages'])
    parser.add_argument('path',nargs='?');parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.command=='select':print(prepare_selection(args.root))
    elif args.command=='export':print(export(args.root,limit=args.limit))
    elif args.command=='import':
        if not args.path:parser.error('Review JSON required')
        print(import_review(Path(args.path),args.root))
    else:
        selection=read(args.root/'selection.json');prepared=[]
        for clip in selection['clips']:
            value=read(args.root/'clips'/clip['id']/'frames.json')
            if value:prepared.append((clip,value))
        print(write_packets(selection,prepared,args.root))


if __name__=='__main__':main()
