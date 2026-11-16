"""Ten-slot short-window inference, followed by sparse-reference diagnostics."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import cv2
from .recognition_review import read,sha
from . import store,media


def canonical_name(name,aliases):
    return aliases.get((name or '').casefold(),{}).get('canonical',name)


def roster_for(mid):
    from .hud_assisted import parse_vlr
    cache=store.ROOT/'trajectory/assisted/vlr-cache'
    spec=read(Path(__file__).with_name('hud_sources.json'))
    matchid='706374' if mid.startswith('270-') else None
    if matchid is None:raise ValueError('No pinned VLR source for this map')
    pin=read(cache/f'{matchid}.json');html=cache/pin['html_path']
    if sha(html)!=pin['sha256']:raise ValueError('VLR cache changed')
    number=int(mid.split('-m')[1]);vlr=parse_vlr(html.read_text(encoding='utf-8'),number,{1:'split',2:'breeze'}[number])
    roster=[dict(player_uid='vlr:'+p['vlr_player_id'],name=p['name'],agent=p['agent'],team_uid=p['team_name']) for p in vlr['roster']]
    return roster,spec.get('name_aliases',{}),dict(path=str(html.resolve()),sha256=sha(html))


def fresh_reading(reading,aliases):
    row=deepcopy(reading)
    for slot in row.get('slots',[]):
        name=slot.get('name',{})
        if name.get('observed_at_ms')!=row['video_ms']:
            slot['name']={'value':None,'reason':'not_fresh_ocr'}
        elif name.get('value'):
            slot['name']['raw_value']=name['value']
            slot['name']['value']=canonical_name(name['value'],aliases)
    return row


def prepare_jobs(root,output,current):
    jobs=[]
    for batch in current['authoritative_imports']:
        manifest=read(root/batch/'review-manifest.json')
        for row in manifest['samples']:
            if row['task']!='hud_life':continue
            frames=[]
            for entry in row['timeline']:
                path=root/batch/entry['context_path']
                if sha(path)!=row['files'][entry['context_path']]:raise ValueError('Frame changed')
                frames.append(dict(video_ms=entry['video_ms'],path=str(path.resolve()),sha256=sha(path)))
            jobs.append(dict(clip_id=row['sample_id'],source_sample_id=row['sample_id'],
                map_id=row['map_id'],round_num=row['round_num'],fps=5,frames=frames))
    # These two development windows were selected from prior error feedback.
    # Inference receives times/images only, never their human states.
    feedback=read(root/'optimization-001/report.json')['boundary_findings']
    early=[r for r in feedback if r['transition_candidate_ms']<r['human_first_dead_ms']]
    for item in early:
        source=next(j for j in jobs if j['clip_id']==item['sample_id'])
        original=next(r for b in current['authoritative_imports'] for r in read(root/b/'review-manifest.json')['samples'] if r['sample_id']==item['sample_id'])
        center=item['transition_candidate_ms'];frames=[]
        for n,(pts,image) in enumerate(media.frames(Path(original['source_path']),center-1200,center+1800,fps=15)):
            path=output/'refinement-frames'/item['sample_id']/f'{n:03d}.jpg';path.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(path),image):raise OSError(path)
            frames.append(dict(video_ms=pts,path=str(path.resolve()),sha256=sha(path)))
        jobs.append(dict(clip_id=item['sample_id']+'-15fps',source_sample_id=item['sample_id'],
            map_id=source['map_id'],round_num=source['round_num'],fps=15,frames=frames,
            selection_role='development feedback; resampled frames have no new human labels'))
    return jobs


def run(root,output):
    from .hud_full_reader import FullReader
    from .valoscribe_backend import DEFAULT_CACHE,lock_data
    from .hud_slot_binding import SlotBindings
    from .hud_full_state import LifeTracker
    from .team_binding import TeamBindings
    from .trajectory_stage1_video import _hud_colour
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    current=read(root/'CURRENT.json');output.mkdir(parents=True)
    store.atomic_json(output/'input-current.json',current)
    jobs=prepare_jobs(root,output,current);store.atomic_json(output/'jobs.json',jobs)
    layout=Path(__file__).with_name('hud_americas2026.json')
    reader=FullReader(DEFAULT_CACHE/lock_data()['commit'],layout,[],ocr=True)
    modes=('legacy_slot','candidate_slot','legacy_named','candidate_named')
    receipts=[]
    for number,job in enumerate(jobs):
        roster,aliases,pin=roster_for(job['map_id'])
        binding={k:SlotBindings(roster,allow_exact_name_only=k=='candidate') for k in ('legacy','candidate')}
        teams={k:TeamBindings() for k in binding}
        life={k:LifeTracker(policy='rule_candidate' if k.startswith('candidate') else 'legacy') for k in modes}
        reader.identity={};reader.last_layout=None;reader.last_ocr=-1e12
        rows=[];last_forced=-1e12
        for f in job['frames']:
            image=cv2.imread(f['path']);pts=f['video_ms'];force=pts-last_forced>=999
            reading=reader.read(image,pts,force_ocr=force)
            if reading.get('ocr_sampled'):last_forced=pts
            fresh=fresh_reading(reading,aliases)
            assigned={k:t.observe(fresh) for k,t in binding.items()}
            output_slots=[];colours=[]
            for index,raw in enumerate(reading.get('slots',[])):
                colour=_hud_colour(raw,image);colours.append(colour)
                result=dict(slot_index=index,raw=raw,colour=colour,
                    legacy_binding=assigned['legacy'][index],candidate_binding=assigned['candidate'][index])
                for mode in modes:
                    kind='candidate' if mode.startswith('candidate') else 'legacy'
                    named=mode.endswith('named');p=assigned[kind][index]
                    uid=p['player_uid'] if named and p else None if named else f'screen:{index}'
                    agent=p['agent'] if p else raw.get('agent',{}).get('value')
                    result[mode]=life[mode].observe(uid,agent,pts,raw,reading['layout']=='active',identity_ok=not named or p is not None)
                output_slots.append(result)
            mapping={}
            for kind,tracker in teams.items():
                evidence=[dict(colour=c['label'],team_uid=p['team_uid'],identity_verified=True,slot_index=i)
                    for i,(c,p) in enumerate(zip(colours,assigned[kind])) if c.get('label') and p]
                mapping[kind]=tracker.observe(pts,evidence,layout=reading['layout'])
            rows.append(dict(video_ms=pts,layout=reading['layout'],ocr_sampled=reading.get('ocr_sampled'),
                slots=output_slots,team_mapping=mapping,killfeed=reading.get('killfeed',[])))
        result=dict(clip_id=job['clip_id'],source_sample_id=job['source_sample_id'],map_id=job['map_id'],fps=job['fps'],
            observations=rows,binding_intervals={k:t.intervals for k,t in binding.items()},
            team_intervals={k:t.intervals for k,t in teams.items()},roster=roster,roster_pin=pin)
        path=output/'clips'/f'{job["clip_id"]}.json';store.atomic_json(path,result)
        receipts.append(dict(path=str(path.resolve()),sha256=sha(path)))
        print(f'{number+1}/{len(jobs)} {job["clip_id"]} ({len(rows)} frames)',flush=True)
    receipt=dict(version='recognition-fullscreen-1',clips=receipts,jobs_sha256=sha(output/'jobs.json'),
        input_index_sha256=sha(output/'input-current.json'),code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('recognition_fullscreen.py','hud_full_reader.py','hud_full_state.py','hud_slot_binding.py','hud_life_state.py','team_binding.py')},
        layout_sha256=sha(layout),dependency=lock_data(),killfeed_assistance=False)
    store.atomic_json(output/'predictions.json',receipt)
    return evaluate(root,output)


def evaluate(root,output):
    root,output=Path(root),Path(output)
    pin=read(output/'predictions.json');current=read(output/'input-current.json')
    refs={r['sample_id']:r for folder in current['authoritative_imports'].values()
          for r in read(root/folder/'human-manifest.json')['samples'] if r['task']=='hud_life'}
    confusion=Counter();identity=Counter();errors=[];events=[];refinements=[];unknown_ms=Counter();duplicates=Counter()
    for clip in pin['clips']:
        if sha(clip['path'])!=clip['sha256']:raise ValueError('Frozen predictions changed')
        data=read(clip['path']);ref=refs[data['source_sample_id']]
        side,n=ref['slot_id'].split('-');target=int(n)-1+(5 if side=='right' else 0)
        _,aliases,_=roster_for(data['map_id']);truth=canonical_name(ref['player_name'],aliases)
        for i,row in enumerate(data['observations']):
            dt=data['observations'][i+1]['video_ms']-row['video_ms'] if i+1<len(data['observations']) else 0
            for kind in ('legacy','candidate'):
                ids=[s[kind+'_binding']['player_uid'] for s in row['slots'] if s[kind+'_binding']]
                if len(ids)!=len(set(ids)):duplicates[kind]+=1
            for s in row['slots']:
                for mode in ('legacy_slot','candidate_slot','legacy_named','candidate_named'):
                    if s[mode]['value']=='unknown':unknown_ms[f'{data["fps"]}fps:{mode}']+=dt
        if data['fps']==15:
            target_rows=[dict(video_ms=r['video_ms'],raw=r['slots'][target]['raw'],
                candidate=r['slots'][target]['candidate_slot']) for r in data['observations'] if len(r['slots'])>target]
            refinements.append(dict(clip_id=data['clip_id'],frames=len(target_rows),
                first_candidate_dead_ms=next((r['video_ms'] for r in target_rows if r['candidate']['value']=='dead'),None),
                human_last_alive_5fps_ms=ref.get('last_alive_ms'),human_first_dead_5fps_ms=ref.get('first_dead_ms'),
                frame_level_reference='missing: cannot score 15fps life accuracy'))
            continue
        targets={ref['annotation_video_ms']:ref['life_state']}
        for k,value in [('last_alive_ms','alive'),('first_dead_ms','dead')]:
            if ref.get(k) is not None:targets[ref[k]]=value
        for pts,expected in targets.items():
            row=next(r for r in data['observations'] if r['video_ms']==pts)
            if len(row['slots'])<=target:errors.append(dict(sample_id=ref['sample_id'],pts=pts,stage='layout_missing'));continue
            slot=row['slots'][target]
            for kind in ('legacy','candidate'):
                p=slot[kind+'_binding'];outcome='unknown' if not p else 'correct' if p['name'].casefold()==truth.casefold() else 'wrong'
                identity[f'{kind}:{outcome}']+=1
                if outcome!='correct':errors.append(dict(sample_id=ref['sample_id'],pts=pts,stage='slot_binding',mode=kind,outcome=outcome))
            for mode in ('legacy_slot','candidate_slot','legacy_named','candidate_named'):
                value=slot[mode]['value'];confusion[f'{mode}:{expected}->{value}']+=1
                if value!=expected:errors.append(dict(sample_id=ref['sample_id'],pts=pts,stage='life_endpoint',mode=mode,
                    expected=expected,predicted=value,reason=slot[mode].get('reason')))
        if ref.get('first_dead_ms') is not None:
            event=dict(sample_id=ref['sample_id'],human_first_dead_ms=ref['first_dead_ms'])
            for mode in ('legacy_slot','candidate_slot','legacy_named','candidate_named'):
                confirm=next((r['video_ms'] for r in data['observations'] if r['video_ms']>=ref['first_dead_ms'] and
                    len(r['slots'])>target and r['slots'][target][mode]['value']=='dead'),None)
                event[mode]=dict(confirmation_ms=confirm,delay_ms=confirm-ref['first_dead_ms']) if confirm is not None else None
            events.append(event)
    report=dict(version='recognition-fullscreen-report-1',purpose='train_development_diagnostic',independent_acceptance=False,
        predictions_sha256=sha(output/'predictions.json'),clips=len(pin['clips']),endpoint_confusion=dict(confusion),
        named_endpoint_binding=dict(identity),duplicate_identity_output_frames=dict(duplicates),
        descriptive_unknown_slot_ms=dict(unknown_ms),events=events,refinements=refinements,errors=errors,
        whole_clip_death_precision=None,whole_clip_death_recall=None,false_death_events=None,
        unsupported_metrics_reason='Only sparse target-slot references exist; all-slot continuous ground truth is absent',
        limitations=['Unknown duration describes outputs, not errors','Other nine slots are not human-labeled',
            'No killfeed assistance and no calibrated card model','15fps frames have no new human state labels'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k not in ('errors','events')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--evaluate-only',action='store_true');args=p.parse_args()
    print((evaluate if args.evaluate_only else run)(args.root,args.output))
