"""Replay frozen video evidence with opt-in binding and temporal rule candidates."""
import argparse
from collections import Counter
from pathlib import Path
from .recognition_review import read,sha
from .hud_full_state import LifeTracker
from .hud_slot_binding import SlotBindings
from . import store


def run(root, output):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    current=read(root/'CURRENT.json')
    slots=read(root/'slots-001/predictions.json')
    roster=read(root/'slots-001/report.json')['roster']
    predictions=[]
    for unit in slots:
        bindings={mode:SlotBindings(roster,allow_exact_name_only=mode=='candidate') for mode in ('strict','candidate')}
        result=[]
        for row in unit['observations']:
            raw=dict(name=row['raw_name'] if row['ocr_sampled'] else {'value':None},agent=row['agent'])
            bound={mode:t.observe(dict(video_ms=row['video_ms'],layout=row['layout'],slots=[raw]))[0]
                for mode,t in bindings.items()}
            result.append(dict(video_ms=row['video_ms'],**bound))
        predictions.append(dict(sample_id=unit['sample_id'],kind='binding',observations=result))
    for diagnostic in ('diagnostic-002','diagnostic-003'):
        for unit in read(root/diagnostic/'predictions.json'):
            for mode in ('context','cold_start_2s'):
                minimum=unit['observations'][0]['video_ms']+(2000 if mode=='cold_start_2s' else 0)
                trackers={policy:LifeTracker(policy=policy) for policy in ('legacy','rule_candidate')}
                rows=[]
                for row in unit['observations']:
                    if row['video_ms']<minimum:continue
                    raw=row['evidence'];agent=raw.get('agent',{}).get('value')
                    states={key:t.observe(unit['sample_id'],agent,row['video_ms'],raw,row['layout']=='active')
                        for key,t in trackers.items()}
                    rows.append(dict(video_ms=row['video_ms'],**states))
                predictions.append(dict(sample_id=unit['sample_id'],kind='life',mode=mode,observations=rows))
    output.mkdir(parents=True)
    store.atomic_json(output/'predictions.json',predictions)
    references={r['sample_id']:r for imported in current['authoritative_imports'].values()
        for r in read(root/imported/'human-manifest.json')['samples'] if r['task']=='hud_life'}
    findings=[]
    for unit in predictions:
        ref=references[unit['sample_id']]
        if unit['kind']=='binding':
            at=next(o for o in unit['observations'] if o['video_ms']==ref['annotation_video_ms'])
            findings.append(dict(sample_id=unit['sample_id'],kind='binding',expected=ref['player_name'],
                strict=at['strict'],candidate=at['candidate']))
            continue
        targets={ref['annotation_video_ms']:ref['life_state']}
        for key,value in [('last_alive_ms','alive'),('first_dead_ms','dead')]:
            if ref.get(key) is not None:targets[ref[key]]=value
        for pts,expected in targets.items():
            at=next((o for o in unit['observations'] if o['video_ms']==pts),None)
            if at is None:continue
            findings.append(dict(sample_id=unit['sample_id'],kind='endpoint',mode=unit['mode'],video_ms=pts,
                expected=expected,legacy=at['legacy']['value'],rule_candidate=at['rule_candidate']['value']))
        # Measure confirmation after the human first-dead endpoint; do not relabel
        # all other frames. False events away from labels remain unscored.
        if ref.get('first_dead_ms') is not None:
            event=dict(sample_id=unit['sample_id'],kind='event',mode=unit['mode'],
                first_dead_ms=ref['first_dead_ms'],last_alive_ms=ref.get('last_alive_ms'))
            for policy in ('legacy','rule_candidate'):
                confirmed=next((r for r in unit['observations'] if r['video_ms']>=ref['first_dead_ms']
                                and r[policy]['value']=='dead'),None)
                event[policy]=dict(confirmed_at_ms=confirmed['video_ms'],
                    delay_from_first_dead_ms=confirmed['video_ms']-ref['first_dead_ms'],
                    change_interval_ms=confirmed[policy].get('change_interval_ms')) if confirmed else None
            findings.append(event)
    summary={}
    for mode in ('context','cold_start_2s'):
        endpoints=[r for r in findings if r['kind']=='endpoint' and r['mode']==mode]
        events=[r for r in findings if r['kind']=='event' and r['mode']==mode]
        summary[mode]={policy:dict(endpoint_confusion=dict(Counter(f'{r["expected"]}->{r[policy]}' for r in endpoints)),
            death_events=len(events),events_without_confirmation_in_context=sum(r[policy] is None for r in events),
            confirmation_delays_ms=[r[policy]['delay_from_first_dead_ms'] for r in events if r[policy]])
            for policy in ('legacy','rule_candidate')}
    binding=[r for r in findings if r['kind']=='binding']
    summary['binding']={mode:dict(total=len(binding),assigned=sum(r[mode] is not None for r in binding),
        exact_name_correct=sum(r[mode] is not None and r[mode]['name'].casefold()==r['expected'].casefold() for r in binding))
        for mode in ('strict','candidate')}
    cold=[]
    for unit in predictions:
        ref=references[unit['sample_id']]
        if unit['kind']!='life' or unit['mode']!='context' or not ref.get('cold_start') or ref['life_state']!='dead':
            continue
        row=dict(sample_id=unit['sample_id'],kind='death_cold_start')
        for policy in ('legacy','rule_candidate'):
            first=next((r for r in unit['observations'] if r[policy]['value']=='dead'),None)
            row[policy]=None if first is None else first['video_ms']-unit['observations'][0]['video_ms']
        cold.append(row)
    findings.extend(cold)
    summary['death_cold_start']={policy:dict(clips=len(cold),
        without_dead_output=sum(r[policy] is None for r in cold),
        first_dead_output_from_clip_start_ms=[r[policy] for r in cold if r[policy] is not None])
        for policy in ('legacy','rule_candidate')}
    report=dict(purpose='train_development_ablation',independent_acceptance=False,summary=summary,findings=findings,
        inputs={name:sha(root/name) for name in ('CURRENT.json','slots-001/predictions.json',
            'diagnostic-002/predictions.json','diagnostic-003/predictions.json')},
        code_sha256={name:sha(Path(__file__).with_name(name)) for name in
            ('hud_slot_binding.py','hud_life_state.py','hud_full_state.py')},
        limitations=['Rule candidate uses uncalibrated economic-icon death proxy, not a dedicated card classifier',
            'Candidate requires human development review; runtime defaults unchanged',
            'False events outside labeled endpoints cannot be measured from these sparse references',
            'Slot comparison scores exact names; team abbreviations have no independent mapping reference',
            'Cold-start after 2s is an input truncation experiment; no earlier evidence carried forward'])
    store.atomic_json(output/'report.json',report)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(p.parse_args())))
