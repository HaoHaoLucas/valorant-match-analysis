"""Post-inference comparison only: RIB never supplies model identity or life."""
from pathlib import Path
from collections import Counter
import re
from .recognition_review import read,sha
from .alignment import segments_from,map_time
from . import store


def compare(output):
    output=Path(output);selection=read(output/'selection.json')
    predictions={c['clip_id']:read(c['path']) for c in read(output/'model/predictions.json')['clips']}
    comparisons=[];events=[];summary={}
    def normalize(s):
        s=re.sub('[^a-z0-9]','',(s or '').lower())
        return 'cryocells' if s=='cryo' else s
    for selected in selection:
        cid=selected['clip_id'];cfg=read(selected['config_path'])
        if sha(selected['replay_path'])!=selected['replay_sha256'] or sha(selected['config_path'])!=selected['config_sha256']:raise ValueError('Comparison source drift')
        replay=read(selected['replay_path'])['replayData'];rn=selected['round_num']
        rd=next(r for r in replay['rounds'] if r['roundNum']==rn)
        mapping=segments_from(next(r for r in cfg['rounds'] if r['round_num']==rn)['segments'])
        raw=read(output/'corpus/clips'/f'{cid}.json');pred=predictions[cid];counts=Counter()
        for obs,pr in zip(raw['observations'],pred['observations']):
            assert obs['video_ms']==pr['video_ms']
            mapped=map_time(mapping,obs['video_ms']);header_ok=obs['header'].get('round_candidate')==rn
            if mapped is None:counts['unmapped_frames']+=1;continue
            action,error=mapped;t=action+rd['freezetimeEndT']
            for s,p in zip(obs['slots'],pr['slots']):
                name=s['raw'].get('name',{}).get('value');matches=[pid for pid,v in replay['roster'].items() if normalize(v['name'])==normalize(name) and name]
                if len(matches)!=1:counts['identity_join_unresolved']+=1;continue
                pid=matches[0];states=[x for x in rd['playerStates'][pid] if x['t']<=t]
                if not states:counts['rib_state_unavailable']+=1;continue
                rib=states[-1];changes=[];previous=None
                for state in rd['playerStates'][pid]:
                    if previous is not None and state['alive']!=previous:changes.append(state['t'])
                    previous=state['alive']
                near=any(abs(t-at)<=error for at in changes)
                model=p['results']['v1'];legacy=s['valoscribe_adapted']['value'];rule=p['results']['rule']['value'];expected='alive' if rib['alive'] else 'dead'
                eligible=header_ok and obs['layout']=='active' and not near
                row=dict(clip_id=cid,video_ms=obs['video_ms'],slot_index=s['slot_index'],video_ocr_name=name,
                    comparison_only_rib_player_id=pid,rib_round_t_ms=t,alignment_uncertainty_ms=error,
                    header_round_matches=header_ok,near_rib_life_change=near,eligible_for_coarse_comparison=eligible,
                    rib_life=expected,rib_health=rib['health'],video_health=s['raw'].get('health',{}).get('value'),
                    valoscribe_adapted=legacy,rule=rule,model=model['value'])
                comparisons.append(row)
                if eligible:
                    for method,value in [('valoscribe_adapted',legacy),('rule',rule),('model',model['value'])]:counts[f'{method}:{expected}->{value}']+=1
                    if row['video_health'] is not None:counts['hp_compared']+=1;counts['hp_disagreement']+=row['video_health']!=rib['health']
                if model['value']=='dead' and model.get('confirmed_at_ms')==obs['video_ms']:
                    events.append(dict(clip_id=cid,slot_index=s['slot_index'],video_ocr_name=name,
                        death_boundary_ms=model.get('change_interval_ms'),candidate_onset_ms=model.get('candidate_start_ms'),
                        confirmed_at_ms=model.get('confirmed_at_ms'),kind='observed_transition' if model.get('change_interval_ms') else 'dead_cold_start_not_a_timed_death_event',
                        comparison_only_rib_kill_times_ms=[e['t'] for e in rd['events'] if e['type']=='kill' and str(e['targetId'])==pid]))
        summary[cid]=dict(counts)
    report=dict(summary=summary,comparisons=comparisons,events=events,
        limitations=['Coarse clock alignment is not video ground truth; counts are disagreements, not accuracy',
            'RIB identity joins use video OCR only AFTER inference; no roster/life leakage into model',
            'Valoscribe comparison uses pinned local FullReader and legacy adapter, not a fresh unmodified upstream application run',
            'Screen-slot histories are not independently verified named identity intervals',
            'Two windows per map, not whole-match coverage; no independent acceptance'])
    store.atomic_json(output/'comparison.json',report)
    return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    print(compare(p.parse_args().output))
