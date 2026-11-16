"""Bounded numeric-HP review packets from existing frozen HUD evidence."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2

from .hud_information import native_regions,integer_candidate
from .recognition_review import read,sha,check_source
from . import store


def select(candidates,limit=30):
    if not 1<=limit<=30:raise ValueError('HP packets require 1..30 units')
    selected=[];used=set();events=Counter();values=Counter();sides=Counter();episodes=set()
    def take(group,quota):
        for _ in range(quota):
            pool=[c for c in candidates if c['group']==group and c['candidate_id'] not in used and
                  events[c['event_block']]<2 and (c['event_block'],c['slot_index'],c['proposed_value']) not in episodes]
            if not pool:break
            def rank(c):
                return (values[c['proposed_value']],events[c['event_block']],sides[c['side']],
                        -(c['raw_score'] or 0),abs(c['offset_ms']-2000),c['candidate_id'])
            c=min(pool,key=rank);selected.append(c);used.add(c['candidate_id']);events[c['event_block']]+=1
            values[c['proposed_value']]+=1;sides[c['side']]+=1;episodes.add((c['event_block'],c['slot_index'],c['proposed_value']))
    # Rare low HP first. Unfillable quotas move to varied numbers, not adjacent 100s.
    for group,n in [('low',min(10,limit)),('unknown_transition',2),('unknown_proxy',3),('full',5)]:
        take(group,min(n,limit-len(selected)))
    take('varied',limit-len(selected))
    if len(selected)<limit:take('low',limit-len(selected))
    return selected


def prepare(root,output,limit=30):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new packet directory; existing drafts stay intact')
    source=root/'fullscreen-001';receipt=read(source/'predictions.json');current=read(source/'input-current.json')
    originals={r['sample_id']:r for b in current['authoritative_imports']
        for r in read(root/b/'review-manifest.json')['samples']}
    jobs={j['clip_id']:j for j in read(source/'jobs.json')}
    config_path=Path(__file__).with_name('hud_americas2026.json');config=read(config_path)
    candidates={};seen_frames=set();counts=Counter()
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Frozen reader observations changed')
        clip=read(pin['path'])
        if clip['fps']!=5:continue
        original=originals[clip['source_sample_id']]
        check_source(clip['map_id'],original['split'],original['round_num'])
        for index,row in enumerate(clip['observations']):
            if row['layout']!='active':continue
            for s in row['slots']:
                key=(original['asset_id'],row['video_ms'],s['slot_index'])
                if key in seen_frames:continue
                seen_frames.add(key);raw=s['raw'];hp,reason=integer_candidate(raw.get('health',{}),0,100)
                group='low' if hp is not None and 0<=hp<=10 else 'full' if hp==100 else 'varied' if hp is not None else (
                    'unknown_proxy' if raw.get('death_card') else 'unknown_transition')
                counts[group]+=1
                event=f'{clip["map_id"]}:r{original["round_num"]}'
                cid=f'{clip["clip_id"]}:s{s["slot_index"]}:{row["video_ms"]:.3f}'
                identity=s.get('candidate_binding') or {}
                c=dict(candidate_id=cid,source_sample_id=clip['source_sample_id'],source_clip_id=clip['clip_id'],
                    map_id=clip['map_id'],round_num=original['round_num'],split=original['split'],event_block=event,
                    asset_id=original['asset_id'],video_ms=row['video_ms'],slot_index=s['slot_index'],
                    side='left' if s['slot_index']<5 else 'right',proposed_value=hp,raw_score=raw.get('health',{}).get('score'),
                    group=group,offset_ms=row['video_ms']-clip['observations'][0]['video_ms'],
                    name=identity.get('name') or raw.get('name',{}).get('value'),
                    proxy_candidate=raw.get('death_card'),bar_candidate=raw.get('health_bar_evidence',{}).get('active_candidate'),
                    frame=jobs[clip['clip_id']]['frames'][index],
                    context=[jobs[clip['clip_id']]['frames'][i] for i in sorted({max(0,index-2),index,min(len(clip['observations'])-1,index+2)})])
                # One best observation per value/slot/event/group, not neighboring frames.
                dedupe=(event,s['slot_index'],hp,group)
                before=candidates.get(dedupe)
                if before is None or (c['raw_score'] or 0,-abs(c['offset_ms']-2000))>(before['raw_score'] or 0,-abs(before['offset_ms']-2000)):
                    candidates[dedupe]=c
    ordered=select(list(candidates.values()),limit)
    output.mkdir(parents=True);units=[];pixel_seen=set();image_cache={}
    for c in ordered:
        frame=c['frame'];path=Path(frame['path'])
        if sha(path)!=frame['sha256']:raise ValueError('Source frame drift')
        image=cv2.imread(str(path));regions=native_regions(config,'active',c['slot_index'],image.shape)
        hx,hy,hw,hh=regions['health'];roi=image[hy:hy+hh,hx:hx+hw]
        pixel_hash=hashlib.sha256(roi.tobytes()).hexdigest()
        if pixel_hash in pixel_seen:continue
        pixel_seen.add(pixel_hash);sid=f'hp-{len(units)+1:02d}';folder=output/'evidence'/sid;folder.mkdir(parents=True)
        files={}
        def save(name,pixels):
            target=folder/name
            if not cv2.imwrite(str(target),pixels):raise OSError(target)
            rel=target.relative_to(output).as_posix();files[rel]=sha(target);return rel
        x,y,w,h=regions['card'];card=save('card.png',image[y:y+h,x:x+w]);health=save('health.png',roi)
        context=[]
        for i,f in enumerate(c['context']):
            fp=Path(f['path'])
            if sha(fp)!=f['sha256']:raise ValueError('Context frame drift')
            im=cv2.imread(str(fp));context.append(dict(video_ms=f['video_ms'],card_path=save(f'context-{i}.png',im[y:y+h,x:x+w])))
        units.append(dict(unit_id=sid,**{k:v for k,v in c.items() if k not in ('frame','context','offset_ms')},
            source_frame_path=str(path.resolve()),source_frame_sha256=frame['sha256'],
            card_path=card,health_path=health,health_box_px=regions['health'],card_box_px=regions['card'],
            health_pixel_sha256=pixel_hash,files=files,context=context,
            review_status='pending',readable=True if c['proposed_value'] is not None else None,
            value=c['proposed_value'],validity='applicable' if c['proposed_value'] is not None and c['bar_candidate'] is True else 'uncertain',
            reviewer=None,reviewer_type=None,label_source=None,prediction_seen=True,annotation_mode='assisted',notes=None))
    manifest=dict(version='hud-health-review-1',purpose='train_development_only',samples=units,
        provenance=dict(raw_reader_receipt_sha256=sha(source/'predictions.json'),layout_sha256=sha(config_path),
            source_index_sha256=sha(source/'input-current.json')),
        selection_summary=dict(candidate_frames_by_group=dict(counts),deduplicated_candidates=len(candidates),
            selected=len(units),groups=dict(Counter(r['group'] for r in units)),values=dict(Counter(str(r['proposed_value']) for r in units)),
            independent_event_blocks=len({r['event_block'] for r in units}),
            pixel_duplicates_removed=len(ordered)-len(units)),
        truth_policy='Pre-filled candidates are not labels. Visible digits and current-HP validity are separate.')
    store.atomic_json(output/'review-manifest.json',manifest)
    template=Path(__file__).with_name('hud_health_review.html').read_text(encoding='utf-8')
    (output/'review.html').write_text(template.replace('/*MANIFEST*/',json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    return dict(review=str((output/'review.html').resolve()),**manifest['selection_summary'])


def import_reviews(batch,reviewed,output):
    batch,output=Path(batch),Path(output);original=read(batch/'review-manifest.json');incoming=read(reviewed)
    if incoming.get('version')!=original['version']:raise ValueError('Wrong HP review version')
    before={s['unit_id']:s for s in original['samples']};rows=incoming.get('samples',[])
    if len(rows)!=len(before) or {s['unit_id'] for s in rows}!=set(before):raise ValueError('Review inventory changed')
    editable={'review_status','readable','value','validity','reviewer','reviewer_type','label_source','notes','reviewed_at'}
    refs=[];pending=[];unknown=[]
    for row in rows:
        source=before[row['unit_id']]
        if {k:v for k,v in row.items() if k not in editable}!={k:v for k,v in source.items() if k not in editable}:
            raise ValueError('Protected HP source/provenance changed')
        check_source(row['map_id'],row['split'],row['round_num'])
        for p,digest in source['files'].items():
            if sha(batch/p)!=digest:raise ValueError('HP evidence changed')
        if row.get('review_status')=='pending':pending.append(row['unit_id']);continue
        if row.get('review_status') not in ('confirmed','uncertain'):raise ValueError('Invalid review status')
        if row.get('reviewer_type')!='human' or not row.get('reviewer') or row.get('label_source')!='human_video':raise ValueError('Human HP review required')
        if row.get('validity') not in ('applicable','stale_or_transition','not_displayed','uncertain'):raise ValueError('Explicit numeric validity required')
        if row['review_status']=='uncertain':
            if row.get('readable') is not None or row.get('value') is not None:raise ValueError('Uncertain readability must not contain a numeric label')
            unknown.append(row['unit_id'])
        elif type(row.get('readable')) is not bool:raise ValueError('Explicit readability required')
        elif row['readable']:
            value,_=integer_candidate({'value':row.get('value')},0,100)
            if value is None:raise ValueError('Readable HP requires an integer 0..100')
            if row['validity']=='not_displayed':raise ValueError('Displayed digits cannot be marked not displayed')
        elif row.get('value') is not None:raise ValueError('Unreadable HP value must be null')
        label=dict(verified=row['review_status']=='confirmed',human_checked=True,readable=row['readable'],value=row['value'],
            validity=row['validity'],unknown_reason='human_readability_uncertain' if row['review_status']=='uncertain' else None,
            reviewer=row['reviewer'],reviewer_type='human',label_source='human_video',prediction_seen=True,annotation_mode='assisted',
            crop_sha256=source['files'][source['health_path']],reviewed_at=row.get('reviewed_at'),notes=row.get('notes'))
        refs.append(dict(sample_id=row['source_sample_id'],asset_id=row['asset_id'],video_ms=row['video_ms'],slot_index=row['slot_index'],
            split=row['split'],map_id=row['map_id'],event_block=row['event_block'],labels={'health':label}))
    if not refs:raise ValueError('No reviewed HP units')
    if output.exists():raise ValueError('Use a new HP import directory')
    output.mkdir(parents=True);(output/'human-reviews.json').write_bytes(Path(reviewed).read_bytes())
    result=dict(version='hud-field-reference-1',references=refs,batch_manifest_sha256=sha(batch/'review-manifest.json'),
        pending_units=pending,uncertain_units=unknown,independent_acceptance=False)
    store.atomic_json(output/'field-references.json',result)
    # Frozen suggestions are compared only after the human reference is saved.
    # Numeric transcription and applicability-to-current-HP are scored separately.
    from .hud_field_evaluation import evaluate
    observations=[]
    for row in original['samples']:
        value=row.get('proposed_value',row.get('value'))
        observations.append(dict(asset_id=row['asset_id'],video_ms=row['video_ms'],slots=[dict(slot_index=row['slot_index'],
            fields=dict(health=dict(value=value,crop={'image_sha256':row['files'][row['health_path']]}),
                health_readability=dict(value='readable_candidate' if value is not None else None)))]))
    displayed=evaluate(observations,refs)
    applicable=evaluate(observations,[r for r in refs if r['labels']['health']['validity']=='applicable'])
    store.atomic_json(output/'feedback.json',dict(purpose='assisted_development_feedback',independent_acceptance=False,
        displayed_digit_transcription=displayed,applicable_current_health=applicable,
        invalid_or_uncertain_values_are_not_alive_evidence=True,
        limitations=['Prediction-exposed, targeted samples; not independent or population accuracy',
            'Death/stale display digits are not current valid HP']))
    return dict(reviewed=len(refs),confirmed=len(refs)-len(unknown),uncertain=len(unknown),pending=len(pending),output=str(output.resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--limit',type=int,default=30)
    a=sub.add_parser('import-reviews')
    for name in ('batch','reviewed','output'):a.add_argument('--'+name,type=Path,required=True)
    args=vars(p.parse_args());command=args.pop('command');print((prepare if command=='prepare' else import_reviews)(**args))
