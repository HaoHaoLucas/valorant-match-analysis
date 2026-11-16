"""Replay a single temporal-rule change; freeze before reading human references."""
import argparse
from collections import Counter
from pathlib import Path
from .hud_life_state import VisualLifeTracker
from .hud_life_gap import GapTolerantLifeTracker
from .recognition_review import read,sha
from . import store


def run(root,output):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new experiment directory')
    source=root/'fullscreen-001';receipt=read(source/'predictions.json')
    predictions=[];unknown=Counter();duration=Counter()
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Frozen video evidence changed')
        clip=read(pin['path']);trackers={}
        for kind in ('slot','named'):
            trackers['old_'+kind]=VisualLifeTracker(allow_rule_proxy=True)
            trackers['new_'+kind]=GapTolerantLifeTracker()
        rows=[]
        for n,row in enumerate(clip['observations']):
            dt=clip['observations'][n+1]['video_ms']-row['video_ms'] if n+1<len(clip['observations']) else 0
            slots=[]
            for s in row['slots']:
                p=s['candidate_binding'];states={}
                for mode,t in trackers.items():
                    named=mode.endswith('named');uid=p['player_uid'] if named and p else None if named else f'slot:{s["slot_index"]}'
                    states[mode]=t.observe(uid,p['agent'] if p else s['raw'].get('agent',{}).get('value'),
                        row['video_ms'],s['raw'],row['layout']=='active',identity_ok=not named or p is not None)
                    duration[f'{clip["fps"]}fps:{mode}']+=dt
                    if states[mode]['value']=='unknown':unknown[f'{clip["fps"]}fps:{mode}']+=dt
                slots.append(dict(slot_index=s['slot_index'],states=states))
            rows.append(dict(video_ms=row['video_ms'],slots=slots))
        predictions.append(dict(clip_id=clip['clip_id'],source_sample_id=clip['source_sample_id'],fps=clip['fps'],observations=rows))
    output.mkdir(parents=True)
    store.atomic_json(output/'predictions.json',dict(clips=predictions,input_receipt_sha256=sha(source/'predictions.json'),
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('hud_life_gap.py','hud_life_state.py','hud_life_gap_experiment.py')}))
    # Imported human labels never enter inference or its temporal thresholds.
    index=read(source/'input-current.json')
    refs={r['sample_id']:r for folder in index['authoritative_imports'].values() for r in read(root/folder/'human-manifest.json')['samples'] if r['task']=='hud_life'}
    jobs={j['clip_id']:j for j in read(source/'jobs.json')}
    originals={r['sample_id']:r for b in index['authoritative_imports'] for r in read(root/b/'review-manifest.json')['samples']}
    events=[];refinements=[];endpoint=Counter();lookup={}
    for clip in predictions:
        ref=refs[clip['source_sample_id']];side,number=ref['slot_id'].split('-');target=int(number)-1+(5 if side=='right' else 0)
        asset=originals[clip['source_sample_id']]['asset_id']
        for r in clip['observations']:
            for s in r['slots']:lookup.setdefault((asset,r['video_ms'],s['slot_index']),s['states'])
        if clip['fps']==15:
            refinements.append(dict(clip_id=clip['clip_id'],human_first_dead_5fps_ms=ref.get('first_dead_ms'),
                first_dead={m:next((r['video_ms'] for r in clip['observations'] if r['slots'][target]['states'][m]['value']=='dead'),None) for m in trackers},
                note='Confirmation time only; no new 15fps frame-level truth'))
            continue
        targets={ref['annotation_video_ms']:ref['life_state']}
        for key,state in [('last_alive_ms','alive'),('first_dead_ms','dead')]:
            if ref.get(key) is not None:targets[ref[key]]=state
        for pts,expected in targets.items():
            row=next(r for r in clip['observations'] if r['video_ms']==pts)
            for mode,state in row['slots'][target]['states'].items():endpoint[f'{mode}:{expected}->{state["value"]}']+=1
        if ref.get('first_dead_ms') is not None:
            event=dict(sample_id=ref['sample_id'],human_first_dead_ms=ref['first_dead_ms'])
            for mode in trackers:
                event[mode]=next((r['video_ms'] for r in clip['observations'] if r['video_ms']>=ref['first_dead_ms'] and r['slots'][target]['states'][mode]['value']=='dead'),None)
            events.append(event)
    hp=read(root/'health-import-001/field-references.json')['references'];health=[]
    for r in hp:
        label=r['labels']['health']
        if label.get('verified') is not True or label.get('validity')!='applicable' or not label.get('readable') or not label.get('value',0)>0:continue
        states=lookup[(r['asset_id'],r['video_ms'],r['slot_index'])]
        health.append(dict(sample_id=r['sample_id'],value=label['value'],states={m:s['value'] for m,s in states.items()}))
    report=dict(purpose='development_temporal_proxy_gap_ablation',independent_acceptance=False,
        predictions_sha256=sha(output/'predictions.json'),proxy_gap_ms=150,clips=len(predictions),events=events,refinements=refinements,
        endpoint_confusion=dict(endpoint),events_without_confirmation={m:sum(e[m] is None for e in events) for m in trackers},
        observed_unknown_fraction={k:unknown[k]/v if v else None for k,v in duration.items()},
        positive_hp_reference_count=len(health),positive_hp_false_dead={m:sum(h['states'][m]=='dead' for h in health) for m in trackers},
        positive_hp_findings=health,whole_clip_death_precision=None,whole_clip_death_recall=None,
        limitations=['HP references are assisted development labels, not independent accuracy',
            'Missing proxy samples remain unknown and add no positive support time',
            'Continuous all-slot life references absent; newly asserted deaths outside sparse references are unassessed',
            'No runtime defaults changed; economic proxy remains uncalibrated'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k not in ('events','endpoint_confusion','positive_hp_findings')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(p.parse_args())))
