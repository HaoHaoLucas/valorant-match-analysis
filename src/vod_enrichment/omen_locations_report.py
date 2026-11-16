"""Four-map position/owner regression and timing independence, without decoding."""
import copy
import hashlib
import json
import math
from collections import Counter

from . import store, omen_locations, omen_instances as legacy, omen_cast_tracks, omen_cast_instances, omen_colours
from .replay import context
from .omen_instance_evaluate import automatic
from .omen_cast_report import fixed_regression
from .attribution_features import inverse_points

OUT = store.ROOT/'validation/omen-locations-v1'


def unresolved_reason(row):
    if row['conflicts']: return 'evidence_conflict_review_required'
    if not row['candidate_cast_ids']: return 'no_cast_candidate'
    if not row['player_id']: return 'identity_evidence_insufficient'
    if not row['cast_id']: return 'cast_ambiguous_or_evidence_contested'
    if not row['estimate']: return 'timing_unavailable'
    return None


def regression(results):
    references=legacy.read_current(store.ROOT/'reports/omen-center-launch-candidate.json')
    rows=[]
    for ref in references['rows']:
        if ref['status']!='evaluated':continue
        cfg=legacy.read_current(store.ROOT/'configs'/f"{ref['map_id']}.json")
        x,y,_,_=cfg['minimap']['rect'];target=[ref['landing_reference'][0]+x,ref['landing_reference'][1]+y]
        lo,hi=min(ref['source_pts']),max(ref['source_pts'])
        matched=[]
        for row in results[ref['map_id'],ref['round_num']]['rows']:
            err=math.dist(target,inverse_points([row['center_plot_percent']],cfg['minimap'])[0])
            a,b=row['source_video_window_ms']
            aliases={row['id'],*row['legacy_ids']}
            episode=bool(aliases & {m['position_id'] for m in ref['matches']}) or max(lo,a)<=min(hi,b)
            if err<=5 and episode:
                matched.append({'id':row['id'],'player_id':row['player_id'],'error_px':err})
        owners={r['player_id'] for r in matched if r['player_id']}
        rows.append({'map_id':ref['map_id'],'round_num':ref['round_num'],'matches':matched,
            'owner_reference':ref['owner_reference'],
            'owner_result':'unknown' if not owners else 'correct' if owners=={ref['owner_reference']} else 'wrong_or_conflicting'})
    return {'readable_references':len(rows),'tolerance_native_px':5,'center_hits':sum(bool(r['matches']) for r in rows),
            'owner_counts':dict(Counter(r['owner_result'] for r in rows)),'rows':rows}


def build():
    exports={'automatic':{},'corrected':{}};native={'automatic':{},'corrected':{}}
    errors=[];artifact_states=Counter();casts_total=0;manual_ids=[];parameter_checked=0
    bindings=legacy.read_current(store.ROOT/'reports/manual-omen-bindings.json').get('bindings',{})
    for mid in legacy.MAPS:
        cfg=legacy.read_current(store.ROOT/'configs'/f'{mid}.json');model=legacy.parameters(mid)
        for rnd in cfg['rounds']:
            n=rnd['round_num'];data,history=store.load(mid,n)
            payload=context(mid,n)|(data or {})|{'revision':len(history),'manual_cast_bindings':bindings}
            artifact=omen_cast_tracks.current(payload,cfg);artifact_states[artifact['status']]+=1
            casts_total+=sum(c['ability_id']=='dark-cover' for c in payload['casts'])
            calibration=omen_colours.current(payload,cfg)
            for kind,p in [('automatic',automatic(mid,n)),('corrected',payload)]:
                result=omen_locations.derive(p,cfg,artifact,model,calibration)
                exports[kind][mid,n]={'map_id':mid,'round_num':n,**result}
                native[kind][mid,n]=omen_cast_instances.derive({**p,'manual_cast_bindings':bindings},cfg,model,artifact)
                altered=copy.deepcopy(model)
                if altered.get('speed_px_s'):altered['speed_px_s']={k:v*1.7 for k,v in altered['speed_px_s'].items()}
                if altered.get('expansion_ms') is not None:altered['expansion_ms']+=900
                altered['duration_ms']=23000
                without=copy.deepcopy(result)
                for row in without['rows']:row.pop('estimate')
                for params in ({},altered):
                    compared=omen_locations.derive(p,cfg,artifact,params,calibration)
                    for row in compared['rows']:row.pop('estimate')
                    if compared!=without:errors.append([mid,n,kind,'timing_changed_identity'])
                parameter_checked+=len(result['rows'])
            actual=exports['corrected'][mid,n]['rows']
            for record in payload.get('smoke_position_candidates',[]):
                if record['quality']['method']=='manual' and record['quality']['status']!='unknown':
                    found=[r for r in actual if record['id']==r['id'] or record['id'] in r['legacy_ids']]
                    if len(found)!=1 or math.dist(found[0]['center_plot_percent'],record['samples'][0]['point'])>.001:
                        errors.append([mid,n,record['id'],'manual_position_changed'])
                    manual_ids.append(record['id'])
    protected=legacy.read_current(OUT/'protected.json')
    from pathlib import Path
    changed=[p for p,h in protected.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    summary={};failures=[]
    for kind,rounds in exports.items():
        allrows=[r for result in rounds.values() for r in result['rows']]
        summary[kind]={'positions':len(allrows),'player_resolved':sum(bool(r['player_id']) for r in allrows),
            'cast_resolved':sum(bool(r['cast_id']) for r in allrows),
            'unknown_owner':sum(not r['team'] for r in allrows),'possible_omen':sum(r['omen_status']=='possible' for r in allrows),
            'unique_supported_cast_candidates':len({c for r in allrows for c in r['supported_cast_ids']})}
        summary[kind]['unresolved_reasons']=dict(Counter(filter(None,map(unresolved_reason,allrows))))
        summary[kind]['by_map']={mid:{'rounds':sum(key[0]==mid for key in rounds),
            'positions':sum(len(v['rows']) for key,v in rounds.items() if key[0]==mid),
            'player_resolved':sum(bool(r['player_id']) for key,v in rounds.items() if key[0]==mid for r in v['rows']),
            'cast_resolved':sum(bool(r['cast_id']) for key,v in rounds.items() if key[0]==mid for r in v['rows'])} for mid in legacy.MAPS}
        if kind=='corrected':
            failures=[{'map_id':mid,'round_num':n,'id':r['id'],'reason':unresolved_reason(r),
                'center_plot_percent':r['center_plot_percent'],'candidate_cast_ids':r['candidate_cast_ids'],
                'conflicts':r['conflicts']} for (mid,n),v in rounds.items() for r in v['rows'] if unresolved_reason(r)]
        store.atomic_json(OUT/f'locations-{kind}.json',{'rounds':list(rounds.values())})
    old=legacy.read_current(store.ROOT/'validation/omen-cast-tracks/omen-smokes-before.json')
    old_rows=[r for rnd in old.get('rounds',[]) for r in rnd['rows']]
    baseline={'unit':'per_cast_output_not_position_accuracy','casts':len(old_rows),
        'casts_with_position':sum(r.get('center_plot_percent') is not None for r in old_rows),
        'confidence':dict(Counter(r['confidence'] for r in old_rows))}
    report={'rounds':len(exports['corrected']),'casts':casts_total,'artifacts':dict(artifact_states),
        'metrics':summary,'old_per_cast_baseline':baseline,'position_regression':{k:regression(v) for k,v in exports.items()},
        'cast_selector_regression':{k:fixed_regression(store.ROOT,v) for k,v in native.items()},
        'parameter_independence_rows':parameter_checked,'manual_position_records_checked':len(manual_ids),
        'protected_files_changed':changed,'errors':errors,'accuracy_is_not_coverage':True,
        'resolver_digest':store.digest(omen_locations.__file__ and Path(omen_locations.__file__).read_text(encoding='utf-8'))}
    store.atomic_json(OUT/'failures.json',{'rows':failures,'meaning':'Retained ambiguity, not proof of a wrong position'})
    store.atomic_json(OUT/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if 'regression' not in k},ensure_ascii=False))
    return report


if __name__=='__main__':build()
