"""Source-first smoke crops, reviewed YOLO labels and series-isolated splits.

Predictions are proposals only. `review` requires explicit complete-frame review;
`prepare` refuses pending labels and never exports them as negative images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import store
from .smoke_registry import CLASSES, RULES, manifest, compatible

ROOT = store.ROOT/'yolo'
VERSION = 'smoke-dataset-1'


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def freeze_splits(configs, root=ROOT):
    path = root/'splits.json'
    result = read(path, {'version': VERSION, 'maps': {}})
    source_splits=result.setdefault('source_video_splits',{})
    for config in configs:
        mid = config['map_id']
        role = config.get('role')
        split = {'calibration': 'train', 'regression': 'val', 'validation': 'val', 'holdout': 'test'}.get(role)
        if split is None:
            raise ValueError(f'{mid}: explicit calibration/regression/holdout role required')
        row = {'series_id': mid.split('-')[0], 'asset_id': config['video']['asset_id'], 'split': split}
        # Several independently recovered clips can come from one broadcast.
        # Distinct asset IDs must not let that original video cross splits.
        video_id=config['video'].get('video_id')
        if video_id:
            if video_id in source_splits and source_splits[video_id]!=split:
                raise ValueError('Original source video crosses dataset splits')
            source_splits[video_id]=split
        if mid in result['maps'] and result['maps'][mid] != row:
            raise ValueError('Frozen source split cannot be reassigned')
        result['maps'][mid] = row
    for key in ('series_id', 'asset_id'):
        grouped = defaultdict(set)
        for r in result['maps'].values():
            grouped[r[key]].add(r['split'])
        if any(len(v)>1 for v in grouped.values()):
            raise ValueError(f'{key} crosses dataset splits')
    store.atomic_json(path, result)
    return result


def export(maps, count=3500, root=ROOT, source_root=store.ROOT):
    # Export writes the manifest repeatedly while decoding. Serialize with
    # reviews so a newer annotation cannot be overwritten by its cached copy.
    with store.locked(root/'dataset-review'):
        return _export(maps,count,root,source_root)


def _export(maps, count, root, source_root):
    import cv2
    from .replay import context
    from .media import frames
    from .smoke_centers import detect
    from .utility_temporal import inverse_time
    from .alignment import segments_from
    from .smoke_layout import template,check as check_layout
    configs = [read(source_root/'configs'/f'{mid}.json') for mid in maps]
    if any(c is None or not c.get('minimap') for c in configs):
        raise ValueError('Every source needs an existing calibrated minimap config')
    splits = freeze_splits(configs, root)
    data = read(root/'manifest.json', {'version': VERSION, 'registry': manifest(), 'images': []})
    known = {r['id'] for r in data['images']}
    hashes = {r['image_sha256']: r['split'] for r in data['images']}
    limit = max(1, math.ceil(count/sum(len(c['rounds']) for c in configs)))
    (root/'images').mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        mid = cfg['map_id']; split = splits['maps'][mid]['split']
        asset = store.asset_path(cfg['video']['asset_id'], source_root)
        x,y,w,h = cfg['minimap']['rect']
        layout_template=template(context(mid,cfg['rounds'][0]['round_num'])['map_name'],cfg['minimap'])
        source_digest = store.digest([cfg['video']['asset_id'], asset.stat().st_size, asset.stat().st_mtime_ns])
        for rnd in cfg['rounds']:
            number = rnd['round_num']; ctx = context(mid, number)
            segments = segments_from(rnd['segments'])
            requested = []
            for c in ctx['casts']:
                if c['ability_id'] not in RULES:
                    continue
                pts = inverse_time(segments, c['action_ms'])
                if pts is not None:
                    requested.extend(pts+d for d in (0, 500, 1500, 3000))
            live = [s for s in segments if s.kind == 'live']
            # Uniform samples are unlabelled controls, NOT assumed negatives.
            for s in live:
                requested.extend(s.video_start_ms+(s.video_end_ms-s.video_start_ms)*i/9 for i in range(1,9))
            requested = sorted({round(t/100)*100 for t in requested if any(s.video_start_ms<=t<s.video_end_ms for s in live)})
            if len(requested)>limit:
                requested = [requested[round(i*(len(requested)-1)/max(1,limit-1))] for i in range(limit)]
            for seg in live:
                targets = [t for t in requested if seg.video_start_ms<=t<seg.video_end_ms]
                if not targets:
                    continue
                index = 0
                if all(f'{mid}-r{number}-{int(t)}' in known for t in targets):
                    continue
                for pts, frame in frames(asset, targets[0], min(seg.video_end_ms, targets[-1]+500), fps=10):
                    if pts < targets[index]:
                        continue
                    requested_pts = targets[index]; index += 1
                    iid = f'{mid}-r{number}-{int(requested_pts)}'
                    if iid not in known:
                        crop = frame[y:y+h, x:x+w]
                        if crop.shape[:2] != (h,w):
                            raise ValueError('Minimap outside native frame')
                        ok, encoded = cv2.imencode('.png', crop)
                        if not ok:
                            raise OSError('Unable to encode crop')
                        image_hash = hashlib.sha256(encoded.tobytes()).hexdigest()
                        if image_hash not in hashes:
                            dest = root/'images'/f'{iid}.png'; dest.write_bytes(encoded.tobytes())
                            proposals = []
                            if split != 'test':
                                for hit in detect(crop):
                                    cx,cy = hit['x'],hit['y']; radius=hit['radius_internal_px']
                                    proposals.append({'class_name':'smoke_body', 'box':[max(0,cx-radius),max(0,cy-radius),min(w,cx+radius),min(h,cy+radius)], 'source':'opencv_proposal'})
                            row = {'id':iid,'image':f'images/{iid}.png','image_sha256':image_hash,
                                   'map_id':mid,'round_num':number,'series_id':mid.split('-')[0],
                                   'asset_id':cfg['video']['asset_id'],'source_digest':source_digest,
                                   'source_video_id':cfg['video'].get('video_id'),
                                   'video_ms':pts,'width':w,'height':h,'crop':[x,y,w,h],
                                   'homography':cfg['minimap']['homography'],'split':split,'layout_check':check_layout(crop,layout_template),
                                   'review_status':'pending','proposals':proposals,
                                   'prediction_exposed':split!='test','annotations':[]}
                            data['images'].append(row); hashes[image_hash]=split; known.add(iid)
                    if index==len(targets):
                        break
            store.atomic_json(root/'manifest.json', data)
            print(json.dumps({'map_id':mid,'round_num':number,'crops':len(data['images'])}),flush=True)
    return audit(root)


def validate_review(row, review):
    if review.get('image_sha256') != row['image_sha256'] or review.get('fully_annotated') is not True:
        raise ValueError('Review must match the image hash and certify the complete frame')
    if not isinstance(review.get('prediction_exposed'),bool):
        raise ValueError('Review must record whether predictions were visible')
    if review.get('reviewer_type') not in {'human','assistant_visual_review'} or not review.get('reviewer') or not review.get('note'):
        raise ValueError('Real reviewer identity, type and review note are required')
    if row['split']=='test' and (row['prediction_exposed'] or review.get('prediction_exposed', True)):
        raise ValueError('Final test labels require source-only review before predictions')
    annotations = review.get('annotations')
    if not isinstance(annotations,list):
        raise ValueError('Reviewed negatives require an explicit empty annotation list')
    for a in annotations:
        box=a.get('box',[])
        if a.get('class_name') not in CLASSES or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box):
            raise ValueError('Invalid object class or box')
        x1,y1,x2,y2=box
        if not (0<=x1<x2<=row['width'] and 0<=y1<y2<=row['height']):
            raise ValueError('Box outside the native crop')
        if not a.get('instance_id'):
            raise ValueError('Objects require stable instance IDs; adjacent frames are not new instances')
        if a.get('ability_id') is not None and a['ability_id'] not in RULES and a['ability_id']!='stars':
            raise ValueError('Unknown ability; use null for unresolved identity')
        if a.get('ability_id') and a['ability_id'] not in compatible(a['class_name']) and not (a['class_name']=='astra_star' and a['ability_id']=='stars'):
            raise ValueError('Ability contradicts the visible object class')
        if a.get('team') not in {None,'A','B'} or a.get('occlusion') not in {None,'none','partial','severe'}:
            raise ValueError('Unknown team or occlusion must remain null')
        if a.get('phase') not in {None,'moving','deployed','active','recalled','shield_change'}:
            raise ValueError('Unknown visual phase must remain null')
    return {**row,'review_status':'reviewed','annotations':annotations,
            'prediction_exposed':row['prediction_exposed'] or review['prediction_exposed'],
            'review':{k:review[k] for k in ('reviewer','reviewer_type','note','fully_annotated','prediction_exposed')}}


def review(path, root=ROOT):
    with store.locked(root/'dataset-review'):
        return _review(path, root)


def _review(path, root):
    data=read(root/'manifest.json'); reviews=read(path)
    if not data or not isinstance(reviews,list):
        raise ValueError('Expected manifest and a review array')
    indexed={r['id']:r for r in data['images']}
    for r in reviews:
        if r['id'] not in indexed:
            raise ValueError('Unknown image review')
        indexed[r['id']]=validate_review(indexed[r['id']],r)
    # Append-only review provenance. Do not alter frozen final-test labels.
    if any((root/name).exists() for name in ('test-labels-freeze.json','test-reference-freeze.json')) and any(indexed[r['id']]['split']=='test' for r in reviews):
        raise ValueError('Test labels are frozen')
    store.atomic_json(root/'reviews'/f'{store.digest(reviews)}.json', reviews)
    data['images']=list(indexed.values()); store.atomic_json(root/'manifest.json',data)
    return audit(root)


def audit(root=ROOT):
    data=read(root/'manifest.json',{'images':[]})
    stats=Counter(); instances=defaultdict(set); test_series=defaultdict(set);classes=Counter()
    for r in data['images']:
        stats[f"{r['split']}_{r['review_status']}"]+=1
        if r['review_status']!='reviewed':continue
        stats['reviewed_negative' if not r['annotations'] else 'reviewed_positive']+=1
        if r['annotations']:stats[f"{r['split']}_positive"]+=1
        for a in r['annotations']:
            classes[f"{r['split']}:{a['class_name']}"]+=1
            ability=a.get('ability_id')
            if ability in RULES:
                agent=RULES[ability].agent
                instances[(r['split'],agent)].add((r['map_id'],r['round_num'],a['instance_id']))
                if r['split']=='test':test_series[agent].add(r['series_id'])
    report={'version':VERSION,'counts':dict(stats),'instances':{f'{s}:{a}':len(v) for (s,a),v in instances.items()},
            'test_series':{a:len(v) for a,v in test_series.items()},'all_agent_training_ready':all(
                len(instances[('train',a)]|instances[('val',a)])>=100 for a in {r.agent for r in RULES.values()}),
            'classes':dict(classes),
            'training_ready':stats['train_positive']>0 and stats['val_positive']>0,
            'test_reference_ready':all(len(instances[('test',a)])>=30 and len(test_series[a])>=2 for a in {r.agent for r in RULES.values()})}
    store.atomic_json(root/'dataset-audit.json',report)
    return report


def prepare(root=ROOT, pilot=False):
    with store.locked(root/'dataset-review'):
        return _prepare(root, pilot)


def _prepare(root, pilot):
    state=audit(root)
    if not state['training_ready'] or (not pilot and not state['all_agent_training_ready']):
        raise ValueError('Insufficient reviewed training/validation labels; pending proposals cannot train a model')
    missing=[f'{s}:{c}' for s in ('train','val') for c in CLASSES if not state['classes'].get(f'{s}:{c}')]
    if missing and not pilot:raise ValueError(f'Missing reviewed visual classes: {missing}')
    data=read(root/'manifest.json'); seen={};frozen_rows=[]
    splits=read(root/'splits.json',{'maps':{}})['maps']
    for r in data['images']:
        if splits.get(r['map_id']) != {k:r[k] for k in ('series_id','asset_id','split')}:
            raise ValueError('Image split disagrees with frozen source assignment')
        if r['review_status']!='reviewed' or r['split']=='test':continue
        validate_review(r, r['review'] | {'annotations':r['annotations'],'image_sha256':r['image_sha256']})
        path=(root/r['image']).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path)!=r['image_sha256']:
            raise ValueError('Image changed since review')
        if r['image_sha256'] in seen and seen[r['image_sha256']]!=r['split']:
            raise ValueError('Identical images cross splits')
        seen[r['image_sha256']]=r['split']
        frozen_rows.append(r)
    frozen={'version':VERSION,'images':frozen_rows,'registry':data.get('registry'),
            'splits':{mid:row for mid,row in splits.items() if row['split']!='test'},
            'source_video_splits':{vid:split for vid,split in read(root/'splits.json').get('source_video_splits',{}).items() if split!='test'}}
    digest=store.digest(frozen)
    # Training must consume immutable pixels AND labels, not the mutable review
    # workspace. A later review/prepare must not change a running experiment.
    bundle=root/'training-datasets'/digest
    lists=defaultdict(list)
    for r in frozen_rows:
        path=bundle/'images'/f"{r['id']}.png"
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if sha256(path)!=r['image_sha256']:
                raise ValueError('Frozen training image changed')
        else:
            shutil.copyfile(root/r['image'],path)
            if sha256(path)!=r['image_sha256']:
                raise ValueError('Source changed while copying training image')
        lines=[]
        for a in r['annotations']:
            x1,y1,x2,y2=a['box'];w,h=r['width'],r['height']
            lines.append(f"{CLASSES.index(a['class_name'])} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
        label=bundle/'labels'/f"{r['id']}.txt";label.parent.mkdir(parents=True,exist_ok=True)
        content='\n'.join(lines)
        if label.exists() and label.read_text(encoding='utf-8')!=content:
            raise ValueError('Frozen training label changed')
        if not label.exists():label.write_text(content,encoding='utf-8')
        lists[r['split']].append(path.resolve().as_posix())
    for split,paths in lists.items():
        (bundle/f'{split}.txt').write_text('\n'.join(paths)+'\n',encoding='utf-8')
    content=f"path: {json.dumps(bundle.resolve().as_posix())}\ntrain: train.txt\nval: val.txt\nnames:\n"+''.join(f'  {i}: {name}\n' for i,name in enumerate(CLASSES))
    (bundle/'dataset.yaml').write_text(content,encoding='utf-8')
    store.atomic_json(root/'training-manifests'/f'{digest}.json',frozen)
    training_input={'manifest_sha256':digest,
        'manifest_file':str((root/'training-manifests'/f'{digest}.json').resolve()),
        'splits_sha256':store.digest(read(root/'splits.json')),'pilot':pilot,'counts':state}
    store.atomic_json(bundle/'training-input.json',training_input)
    store.atomic_json(root/'training-input.json',training_input)
    return bundle/'dataset.yaml'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--maps',nargs='+',default=['270-m1','270-m2','274-m1','274-m2']);e.add_argument('--count',type=int,default=3500)
    r=sub.add_parser('review');r.add_argument('reviews',type=Path)
    sub.add_parser('audit');pr=sub.add_parser('prepare');pr.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if a.command=='export':result=export(a.maps,a.count,a.root)
    elif a.command=='review':result=review(a.reviews,a.root)
    elif a.command=='prepare':result=str(prepare(a.root,a.pilot))
    else:result=audit(a.root)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
