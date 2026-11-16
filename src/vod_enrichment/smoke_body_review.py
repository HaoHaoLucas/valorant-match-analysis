"""Human review packets for the isolated body pilot; frozen experiments stay immutable."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
from urllib.parse import quote

from . import store
from .smoke_body_pilot import PILOT, ROOT, read, sha256

BATCH_ONE = [1,16,25,37,0,2,74,80,112,450,65,109,130,131,139,149,135,133,
             165,174,177,189,169,171,200,202,215,308,201,208]
VERSION = 'body-human-review-1'
REVIEW_HINTS = {
    2:'重点看左侧通道：前后帧可见灰色圆形，源帧处与绿色图标重叠。无法确认边界时保留不确定。',
    109:'重点核对 B 区右侧通道与 A 区下方的浅灰圆形，同时检查整图是否还有其他目标。',
    133:'A 区人物与死亡标记密集，注意淡化或消散阶段。前后帧仍无法辨认时保留不确定。',
    171:'B 区右侧相邻通道有多处灰色圆形，视频背景发生变化。请核对目标数量与边界。',
    208:'A 区入口人物高度叠加，背景也在变化。请区分人物图标与烟体，不能确认时不要当作无烟。',
    130:'C 区烟体与人物图标叠加，请结合视频检查完整烟体范围；中心不要跟随人物移动。',
    149:'中部烟体与人物/技能图标靠近，注意烟体上下边界是否偏移。',
    65:'源帧处于转播过渡。确认整张确实没有目标烟体后才选择无烟，不因没有地图自动确认。',
}


def registry_path(root, split='train'):
    if split not in ('train','val'):raise ValueError('Final holdout cannot enter development review')
    return root/('human-reviews.json' if split=='train' else 'validation-human-reviews.json')


def human_records(root, split='train'):
    path=registry_path(root,split)
    return read(path).get('rows',{}) if path.exists() else {}


def next_indices(root=PILOT, limit=30, split='train'):
    """Balanced map coverage from admitted training frames still awaiting human review."""
    if not 1<=limit<=200:raise ValueError('Batch size must be 1..200')
    sources=read(root/'selection.json')['images'];drafts=read(root/'manual-review.json');humans=human_records(root,split)
    used={(r['map_id'],r['round_num']) for r in sources if r['id'] in humans}
    groups={};rng=random.Random(42)
    for i,r in enumerate(sources):
        if r['split']==split and r['id'] not in humans and drafts[str(i)] is not None:
            groups.setdefault(r['map_id'],[]).append(i)
    for pool in groups.values():rng.shuffle(pool)
    chosen=[];counts={};negative_taken=set()
    while len(chosen)<limit and any(groups.values()):
        for mid,pool in sorted(groups.items()):
            if not pool or len(chosen)>=limit:continue
            # Include one clear negative per map after the first positive, when available.
            want_negative=counts.get(mid,0)==1 and mid not in negative_taken
            candidates=[i for i in pool if bool(drafts[str(i)])!=want_negative] or pool
            i=min(candidates,key=lambda j:(sources[j]['map_id'],sources[j]['round_num']) in used)
            chosen.append(i);pool.remove(i);counts[mid]=counts.get(mid,0)+1
            used.add((mid,sources[i]['round_num']))
            if not drafts[str(i)]:negative_taken.add(mid)
    if not chosen:raise ValueError(f'All admitted {split} frames have human reviews')
    return chosen


def validate_record(record, source, split='train'):
    if record.get('id')!=source['id']:raise ValueError('Review source ID mismatch')
    if split not in ('train','val') or source['split']!=split:
        raise ValueError('Review split mismatch or final holdout requested')
    if record.get('image_sha256')!=source['image_sha256']:
        raise ValueError('Source image hash mismatch')
    status=record.get('status')
    if status not in ('confirmed','negative','uncertain'):
        raise ValueError('Drafts cannot be imported as reviewed labels')
    if not isinstance(record.get('reviewer'),str) or not record['reviewer'].strip():
        raise ValueError('Human reviewer required')
    if record.get('reviewer_type')!='human':
        raise ValueError('Human review must be explicit')
    if not isinstance(record.get('note'),str):raise ValueError('Review note must be text')
    try:
        timestamp=datetime.fromisoformat(record['reviewed_at'].replace('Z','+00:00'))
        if timestamp.tzinfo is None:raise ValueError('Missing timezone')
    except (KeyError,TypeError,AttributeError,ValueError) as exc:
        raise ValueError('Review timestamp with timezone required') from exc
    annotations=record.get('annotations')
    if not isinstance(annotations,list):raise ValueError('Annotations must be a list')
    if status!='uncertain' and record.get('fully_checked') is not True:
        raise ValueError('Complete-frame confirmation required')
    if status=='negative' and annotations:raise ValueError('Negative frames cannot contain boxes')
    if status=='confirmed' and not annotations:raise ValueError('Positive confirmation requires boxes')
    if status=='uncertain' and not str(record.get('note','')).strip():
        raise ValueError('Uncertain frames need a reason')
    for a in annotations:
        if not isinstance(a,dict):raise ValueError('Invalid annotation')
        box=a.get('box')
        if not isinstance(box,list) or len(box)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in box):
            raise ValueError('Invalid box coordinates')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=source['width'] and 0<=y1<y2<=source['height']):
            raise ValueError('Box outside source image')
        if a.get('occlusion') not in ('unknown','none','partial','severe'):
            raise ValueError('Invalid occlusion value')
        if not isinstance(a.get('instance_id',''),str):raise ValueError('Invalid instance ID')


def make_clip(source, root=PILOT):
    """Decode a short native-PTS context window; only the preview is re-encoded."""
    import av
    import numpy as np
    video=store.asset_path(source['asset_id'])
    signature=dict(asset=source['asset_id'],size=video.stat().st_size,
                   mtime=video.stat().st_mtime_ns,video_ms=source['video_ms'],crop=source['crop'],version=1)
    folder=root/'review-media';folder.mkdir(parents=True,exist_ok=True)
    key=store.digest(signature)[:24];clip=folder/f'{key}.mp4';receipt=folder/f'{key}.json'
    if receipt.exists():
        cached=read(receipt)
        if clip.exists() and sha256(clip)==cached['sha256']:return clip,cached
    center=source['video_ms']/1000;start=max(0,center-2);end=center+2
    pts=[];pixels=[]
    x,y,w,h=source['crop']
    with av.open(str(video)) as container:
        stream=container.streams.video[0];stream.thread_type='AUTO';fps=stream.average_rate
        container.seek(int(start/float(stream.time_base)),stream=stream,backward=True)
        for frame in container.decode(stream):
            t=float(frame.pts*stream.time_base)
            if t<start:continue
            if t>end:break
            if frame.is_corrupt:raise ValueError('Corrupt source frame')
            crop=frame.to_ndarray(format='rgb24')[y:y+h,x:x+w]
            if crop.shape[:2]!=(h,w):raise ValueError('Invalid native crop')
            pts.append(t);pixels.append(crop)
    if len(pts)<2 or min(abs(t-center) for t in pts)>1/float(fps):
        raise ValueError('Context clip does not cover the source timestamp')
    temporary=clip.with_suffix('.pending.mp4')
    with av.open(str(temporary),'w') as target:
        encoded=target.add_stream('libx264',rate=fps)
        encoded.width=w+w%2;encoded.height=h+h%2;encoded.pix_fmt='yuv420p'
        encoded.time_base=Fraction(1,1000000);encoded.codec_context.time_base=Fraction(1,1000000)
        encoded.options={'crf':'16','preset':'fast'}
        for t,pixel in zip(pts,pixels):
            padded=np.pad(pixel,((0,h%2),(0,w%2),(0,0)),mode='edge')
            frame=av.VideoFrame.from_ndarray(padded,format='rgb24')
            frame.pts=round((t-pts[0])*1000000);frame.time_base=Fraction(1,1000000)
            for packet in encoded.encode(frame):target.mux(packet)
        for packet in encoded.encode():target.mux(packet)
    with av.open(str(temporary)) as check:
        decoded=[float(f.pts*f.time_base) for f in check.decode(video=0)]
    if len(decoded)!=len(pts) or any(abs(t-(s-pts[0]))>.002 for t,s in zip(decoded,pts)):
        raise ValueError('Preview timestamps do not match source frames')
    os.replace(temporary,clip)
    metadata=dict(signature=signature,sha256=sha256(clip),source_start_s=pts[0],
                  frame_times=decoded,anchor_s=center-pts[0],fps=float(fps),
                  source_frame_times=pts,preview_only=True,padded_size=[w+w%2,h+h%2])
    store.atomic_json(receipt,metadata)
    return clip,metadata


def export(root=PILOT, indices=None, clips=True, split='train'):
    selection=read(root/'selection.json')['images'];reviews=read(root/'manual-review.json')
    prior=human_records(root,split);rows=[]
    if split=='val' and indices is None:indices=next_indices(root,200,split)
    for i in BATCH_ONE if indices is None else indices:
        source=selection[i]
        if source['split']!=split:raise ValueError('Training/development review cannot mix splits or include test frames')
        if sha256(ROOT/source['image'])!=source['image_sha256']:raise ValueError('Changed source image')
        circles=reviews[str(i)]
        annotations=[dict(box=[x-r,y-r,x+r,y+r],occlusion='unknown',instance_id='') for x,y,r in circles or []]
        previous=prior.get(source['id'])
        if previous:annotations=previous['annotations']
        row={k:source[k] for k in ('id','image','image_sha256','map_id','round_num','split','width','height','video_ms','asset_id','crop')}
        row.update(selection_index=i,annotations=annotations,
                   review_hint=REVIEW_HINTS.get(i,'先看整张原图，再核对初标框；必要时隐藏框并查看前后帧。'),
                   initial_status=previous['status'] if previous else 'uncertain' if circles is None else 'positive' if circles else 'negative',
                   initial_note=previous.get('note','') if previous else '',
                   base_revision=store.digest(previous) if previous else None)
        if clips:
            path,metadata=make_clip(source,root)
            row['clip_path']=str(path.resolve());row['clip']=metadata
        rows.append(row)
        print(f'Prepared {len(rows)}: {source["id"]}',flush=True)
    packet=dict(version=VERSION,selection_sha256=sha256(root/'selection.json'),images=rows)
    if split=='val':packet['review_split']='val'
    packet_id=store.digest(packet);packet['packet_id']=packet_id
    destination=root/'review-packets'/packet_id[:20];destination.mkdir(parents=True,exist_ok=True)
    store.atomic_json(destination/'packet.json',packet)
    display=json.loads(json.dumps(packet))
    for r in display['images']:
        relative=lambda p:quote(Path(os.path.relpath(p,destination)).as_posix(),safe='/.-')
        r['image_url']=relative(ROOT/r['image'])
        r['source_url']=relative(store.asset_path(r['asset_id'])) if clips else ''
        if clips:r['clip_url']=relative(Path(r['clip_path']))
    template=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    scope='训练样本' if split=='train' else '开发验证样本（不进入训练集，不属于最终盲测）'
    (destination/'review.html').write_text(template.replace('__REVIEW_SCOPE__',scope).replace('__PACKET_JSON__',json.dumps(display,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    store.atomic_json(root/'latest-review-packet.json',dict(packet_id=packet_id,page=str((destination/'review.html').resolve()),frames=len(rows)))
    return destination/'review.html'


def import_review(path, root=PILOT):
    data=read(path)
    if data.get('version')!=VERSION:raise ValueError('Unsupported review export')
    packet_id=data.get('packet_id','')
    if len(packet_id)!=64 or any(c not in '0123456789abcdef' for c in packet_id):raise ValueError('Invalid packet ID')
    packet=read(root/'review-packets'/packet_id[:20]/'packet.json')
    if store.digest({k:v for k,v in packet.items() if k!='packet_id'})!=packet_id:raise ValueError('Changed packet')
    if packet['selection_sha256']!=sha256(root/'selection.json'):raise ValueError('Changed source selection')
    split=packet.get('review_split','train');target=registry_path(root,split)
    sources={r['id']:r for r in packet['images']};incoming=data.get('reviews')
    if not isinstance(incoming,list) or not incoming:raise ValueError('No reviewed frames')
    if len({r['id'] for r in incoming})!=len(incoming):raise ValueError('Duplicate review IDs')
    with store.locked(root/'human-review-lock'):
        current=human_records(root,split);changed=[]
        for record in incoming:
            source=sources.get(record['id'])
            if source is None:raise ValueError('Frame not in packet')
            validate_record(record,source,split)
            if sha256(ROOT/source['image'])!=source['image_sha256']:raise ValueError('Changed image pixels')
            clean={k:record.get(k) for k in ('id','image_sha256','status','reviewer','reviewer_type','fully_checked','note','annotations','reviewed_at')}
            clean.update(packet_id=packet_id,prediction_exposed=True)
            old=current.get(record['id'])
            if old==clean:continue
            if old and datetime.fromisoformat(clean['reviewed_at'].replace('Z','+00:00'))<=datetime.fromisoformat(old['reviewed_at'].replace('Z','+00:00')):
                raise ValueError('Stale review cannot overwrite a newer correction')
            # A user may refine the same packet, but an older packet may not overwrite a newer packet's review.
            if old and old.get('packet_id')!=packet_id and store.digest(old)!=source['base_revision']:
                raise ValueError('Conflicting newer human review; export a fresh packet')
            current[record['id']]=clean;changed.append(record['id'])
        if changed:
            receipt=dict(version=VERSION,packet_id=packet_id,imported_at=datetime.now(timezone.utc).isoformat(),reviews=incoming)
            store.atomic_json(root/'human-review-history'/f'{store.digest(receipt)}.json',receipt)
            store.atomic_json(target,dict(version=VERSION,rows=current))
    return dict(imported=len(changed),reviewed_total=len(current),frozen_experiments_modified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['export','import']);parser.add_argument('path',nargs='?')
    parser.add_argument('--next',action='store_true',dest='next_batch',help='Only unreviewed admitted training frames')
    parser.add_argument('--limit',type=int,default=30)
    parser.add_argument('--split',choices=['train','val'],default='train',help='Separate training and development-validation review')
    args=parser.parse_args()
    if args.command=='import' and not args.path:parser.error('Review JSON path required')
    print(export(indices=next_indices(limit=args.limit,split=args.split) if args.next_batch else None,split=args.split) if args.command=='export' else import_review(Path(args.path)))


if __name__=='__main__':main()
