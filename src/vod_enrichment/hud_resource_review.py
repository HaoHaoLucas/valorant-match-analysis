"""Bounded multi-field card review using the existing HUD field-reference format."""
import argparse
from copy import deepcopy
import json
from datetime import datetime, timezone
from pathlib import Path
from . import store
from .recognition_review import read,sha,check_source
from .hud_resource_run import FIELDS
from .hud_field_evaluation import evaluate_resources


def refresh(batch):
    """Update only the view; retain immutable evidence, manifests and old HTML."""
    batch=Path(batch)
    manifest=read(batch/'review-manifest.json')
    if manifest.get('version')!='hud-resource-review-1':raise ValueError('Wrong resource review version')
    page=batch/'review.html'
    if page.exists():
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=batch/'page-backups'/f'review-{stamp}.html'
        backup.parent.mkdir(exist_ok=True);backup.write_bytes(page.read_bytes())
    template=Path(__file__).with_name('hud_resource_review.html').read_text(encoding='utf-8-sig')
    page.write_text(template.replace('/*MANIFEST*/',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    return dict(cards=len(manifest['samples']),page=str(page.resolve()))


def review_features(row,slot):
    """Visual candidate diversity only; these tags never become reference labels."""
    f=slot['fields'];tags={'agent:'+str(slot.get('agent') or 'unknown'),
        'layout:'+row['layout']['value'],'side:'+slot['screen_side']}
    for name in FIELDS:
        value=f[name]['value']
        if value is None:tag='unknown'
        elif type(value) is bool:tag=str(value)
        elif type(value) is int:tag='zero' if value==0 else 'positive:'+str(value)
        else:continue
        tags.add(name+':'+tag)
    return tags


def prepare(run_dir,output,limit=30,exclude_reference=None):
    run_dir,output=Path(run_dir),Path(output)
    if output.exists():raise ValueError('Use a new packet directory')
    if not 1<=limit<=30:raise ValueError('Packets require 1..30 cards')
    receipt=read(run_dir/'observations.json');pool={};excluded=set();feature_counts={}
    if exclude_reference:
        for r in read(exclude_reference)['references']:
            excluded.add((r['asset_id'],r.get('event_block'),r['slot_index']))
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Observation drift')
        for row in read(pin['path'])['observations']:
            group=row['source_group'];check_source(group['map_id'],group['split'],group['round_num'])
            for slot in row['slots']:
                if not slot.get('card'):continue
                if (row['asset_id'],row['round_uid'],slot['slot_index']) in excluded:continue
                # At most one card per source round/slot; neighboring frames never inflate evidence.
                key=(row['asset_id'],group['map_id'],group['round_num'],slot['slot_index'])
                tags=review_features(row,slot)
                # Keep multiple visual patterns per unit for selection, then choose
                # at most one PTS per source/round/slot for the actual packet.
                pattern=(key,tuple(sorted(tags)))
                if pattern not in pool:pool[pattern]=(tags,row,slot)
    ordered=[];selected=set()
    while pool and len(ordered)<limit:
        pattern,(tags,row,slot)=max(pool.items(),key=lambda item:sum(
            1/(1+feature_counts.get(tag,0)) for tag in sorted(item[1][0])))
        key=pattern[0]
        del pool[pattern]
        if key in selected:continue
        selected.add(key);ordered.append((tags,row,slot))
        for tag in tags:feature_counts[tag]=feature_counts.get(tag,0)+1
    units=[]
    for _,row,slot in ordered:
        files={}
        for crop in slot['crops'].values():
            if sha(crop['path'])!=crop['image_sha256']:raise ValueError('Crop drift')
            files[crop['path']]=crop['image_sha256']
        labels={f:dict(readable=None,value=None,verified=False,validity='uncertain') for f in FIELDS}
        units.append(dict(unit_id=f'resource-{len(units)+1:02d}',asset_id=row['asset_id'],video_ms=row['video_ms'],
            slot_index=slot['slot_index'],event_block=row['round_uid'],**row['source_group'],
            frame=row['source_frame'],card=slot['card'],fields={f:slot['fields'][f] for f in FIELDS},files=files,
            labels=labels,reviewer=None,review_status='pending',prediction_seen=True,annotation_mode='assisted'))
        units[-1]['agent']=slot.get('agent') or 'unknown'
    if not units:raise ValueError('No eligible native cards')
    output.mkdir(parents=True)
    manifest=dict(version='hud-resource-review-1',samples=units,run_receipt=str((run_dir/'observations.json').resolve()),
        run_receipt_sha256=sha(run_dir/'observations.json'),independent_acceptance=False)
    store.atomic_json(output/'review-manifest.json',manifest)
    store.atomic_json(output/'selection-report.json',dict(cards=len(units),candidate_feature_counts=feature_counts,
        excluded_reference_sha256=sha(exclude_reference) if exclude_reference else None,
        policy='diverse_visual_patterns_one_card_per_source_round_slot',independent_acceptance=False))
    template=Path(__file__).with_name('hud_resource_review.html').read_text(encoding='utf-8-sig')
    (output/'review.html').write_text(template.replace('/*MANIFEST*/',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    return dict(cards=len(units),page=str((output/'review.html').resolve()))


def import_reviews(batch,reviewed,output):
    batch,output=Path(batch),Path(output)
    original=read(batch/'review-manifest.json');incoming=read(reviewed)
    if incoming.get('version')!=original['version']:raise ValueError('Review version mismatch')
    before={s['unit_id']:s for s in original['samples']};rows=incoming.get('samples',[])
    if len(rows)!=len(before) or {s['unit_id'] for s in rows}!=set(before):raise ValueError('Inventory mismatch')
    editable={'labels','reviewer','review_status'};refs=[]
    for row in rows:
        old=before[row['unit_id']]
        if {k:v for k,v in row.items() if k not in editable}!={k:v for k,v in old.items() if k not in editable}:
            raise ValueError('Protected provenance changed')
        check_source(row['map_id'],row['split'],row['round_num'])
        for p,digest in row['files'].items():
            if sha(p)!=digest:raise ValueError('Evidence drift')
        if set(row['labels'])!=set(old['labels']):raise ValueError('Field inventory changed')
        labels={}
        for name,label in row['labels'].items():
            if label.get('verified') is not True:continue
            if row.get('review_status')!='confirmed' or not row.get('reviewer'):raise ValueError('Explicit human confirmation required')
            if type(label.get('readable')) is not bool:raise ValueError('Explicit readability required')
            if label.get('validity') not in ('applicable','stale_or_transition','not_displayed','uncertain'):raise ValueError('Invalid applicability')
            value=label.get('value')
            if label['readable']:
                if value is None:raise ValueError('Readable value required')
                maximum={'health':100,'armor':50,'credits':9000,'ultimate_points':20,'ultimate_required':20}.get(name)
                if name.endswith('visible_marks'):maximum=20
                if maximum is not None and (type(value) is not int or not 0<=value<=maximum):raise ValueError('Invalid numeric reference')
                if name=='ultimate_ready' and type(value) is not bool:raise ValueError('Ready must be bool')
                if name=='weapon':
                    from .hud_weapons import WEAPON_IDS
                    if type(value) is not str or value not in WEAPON_IDS:raise ValueError('Invalid weapon label')
                if name.endswith('_resource') and (not isinstance(value,dict) or not value.get('ability_id') or
                    value.get('resource_type')!='charges' or type(value.get('remaining')) is not int or value['remaining']<0):
                    raise ValueError('Explicit semantic resource reference required')
                if name.endswith('_display_state') and value not in ('available','exhausted','cooldown_display','active_display'):
                    raise ValueError('Invalid display state')
            elif value is not None:raise ValueError('Unreadable value must be null')
            crop=old['fields'][name]['crop']
            labels[name]=dict(deepcopy(label),reviewer=row['reviewer'],reviewer_type='human',label_source='human_video',
                crop_sha256=crop['image_sha256'] if crop else None,prediction_seen=True,annotation_mode='assisted')
        if labels:refs.append(dict(asset_id=row['asset_id'],video_ms=row['video_ms'],slot_index=row['slot_index'],
            agent=row.get('agent','unknown'),event_block=row['event_block'],map_id=row['map_id'],split=row['split'],labels=labels))
    if not refs:raise ValueError('No human-confirmed field labels')
    if output.exists():raise ValueError('Use a new import directory')
    if sha(original['run_receipt'])!=original['run_receipt_sha256']:raise ValueError('Run receipt drift')
    observations=[]
    for pin in read(original['run_receipt'])['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Predictions drift')
        observations.extend(read(pin['path'])['observations'])
    result=evaluate_resources(observations,refs)
    output.mkdir(parents=True)
    store.atomic_json(output/'field-references.json',dict(version='hud-field-reference-1',references=refs,independent_acceptance=False))
    (output/'human-reviews.json').write_bytes(Path(reviewed).read_bytes())
    store.atomic_json(output/'feedback.json',result)
    return dict(cards=len(refs),output=str(output.resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--run-dir',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--limit',type=int,default=30)
    a.add_argument('--exclude-reference',type=Path,help='Skip source/round/slots already reviewed')
    a=s.add_parser('import-reviews')
    for n in ('batch','reviewed','output'):a.add_argument('--'+n,required=True,type=Path)
    a=s.add_parser('refresh');a.add_argument('--batch',required=True,type=Path)
    args=vars(p.parse_args());command=args.pop('command');print(dict(prepare=prepare,refresh=refresh,**{'import-reviews':import_reviews})[command](**args))
