"""Compare identical selectors supplied with old or shape-filtered native tracks."""
import copy
import json
import math
from collections import Counter
from . import store, omen_instances as legacy, omen_cast_instances as native
from .replay import context
from .omen_instance_evaluate import automatic
from .omen_cast_report import fixed_regression
from .omen_shape_benchmark import ROOT, PREVIOUS
from .attribution_features import inverse_points


def build():
    if not legacy.read_current(ROOT/'processing-results.json').get('production_files_unchanged'):
        raise ValueError('Complete isolated processing before reporting')
    bindings=legacy.read_current(store.ROOT/'reports/manual-omen-bindings.json').get('bindings',{})
    exports={k:[] for k in ('before','after','before_automatic','after_automatic')}
    palettes={};artifacts={};configs={};models={};payloads={};parameter_errors=[];checked=0
    for mid in legacy.MAPS:
        cfg=legacy.read_current(store.ROOT/'configs'/f'{mid}.json');configs[mid]=cfg
        model=legacy.parameters(mid);models[mid]=model
        for rnd in cfg['rounds']:
            n=rnd['round_num'];key=(mid,n)
            data,history=store.load(mid,n)
            payload=context(mid,n)|(data or {})|{'revision':len(history),'manual_cast_bindings':bindings}
            auto={**automatic(mid,n),'manual_cast_bindings':bindings};payloads[key]=(payload,auto)
            old=legacy.read_current(ROOT/'baseline-tracks'/mid/f'r{n:03d}.json')
            new=legacy.read_current(ROOT/'processed'/mid/f'r{n:03d}.json');artifacts[key]=new
            palettes[key]=legacy.read_current(store.round_dir(mid,n)/'omen-flight.json').get('calibration',{}).get('team_to_colour',{})
            for label,source,material in [('before',old,payload),('after',new,payload),('before_automatic',old,auto),('after_automatic',new,auto)]:
                result=native.derive(material,cfg,model,source)
                exports[label].append({'map_id':mid,'round_num':n,**result})
            native_rows={r['cast_id']:r for r in exports['after_automatic'][-1]['rows'] if r.get('basis') in ('flight_path','flight_partial')}
            if native_rows and model:
                changed=copy.deepcopy(model)
                if changed.get('speed_px_s'):
                    changed['speed_px_s']={k:v*1.7 for k,v in changed['speed_px_s'].items()}
                if changed.get('expansion_ms') is not None:changed['expansion_ms']+=1000
                changed['duration_ms']=17000
                # Shape association must remain independent of timing parameters.
                compare=native.derive(auto,cfg,changed,new)
                for row in compare['rows']:
                    if row['cast_id'] not in native_rows:continue
                    before=native_rows[row['cast_id']];checked+=1
                    if any(row.get(k)!=before.get(k) for k in ('center_plot_percent','track_ids','basis','confidence','association_alternatives')):parameter_errors.append(row['cast_id'])
                    if row['estimate'] and (row['estimate']==before['estimate'] or abs(row['estimate']['end_ms']-row['estimate']['start_ms']-17000)>.001):parameter_errors.append(row['cast_id']+':timing')
    def flattened(label):return {r['cast_id']:r for rnd in exports[label] for r in rnd['rows']}
    def metrics(label):
        rows=list(flattened(label).values())
        return {'casts':len(rows),'basis':dict(Counter(r.get('basis') or 'missing' for r in rows)),'confidence':dict(Counter(r['confidence'] for r in rows)),
                'missing':sum(r['center_plot_percent'] is None for r in rows),'native_path_casts':sum(bool(r.get('track_ids')) for r in rows)}
    changes=[];colour_counts={};unique_stop={};default=legacy.read_current(PREVIOUS/'baseline/omen-smokes.json')
    default_rows={r['cast_id']:r for rnd in default['rounds'] for r in rnd['rows']}
    for label in ('before_automatic','after_automatic'):
        buckets={};unique=set()
        for rnd in exports[label]:
            key=rnd['map_id'],rnd['round_num'];players={p['player_id']:p for p in payloads[key][0]['players']}
            artifact=artifacts[key] if label=='after_automatic' else legacy.read_current(ROOT/'baseline-tracks'/key[0]/f'r{key[1]:03d}.json')
            lookup={t['id']:t for t in artifact.get('tracks',[])}
            for row in rnd['rows']:
                colour=palettes[key].get(players[row['player_id']]['team'],'unknown');bucket=buckets.setdefault(rnd['map_id']+':'+colour,Counter())
                bucket['casts']+=1;bucket['native_paths']+=bool(row.get('track_ids'));bucket['located']+=row['center_plot_percent'] is not None
                if any(lookup[t].get('end_reason')=='observed_stop' and len(lookup[t]['edges'])==1 for t in row.get('track_ids',[]) if t in lookup):unique.add(row['cast_id'])
        colour_counts[label]={k:dict(v) for k,v in buckets.items()};unique_stop[label]=len(unique)
    old=flattened('before');new=flattened('after');manual_errors=[];reviewed_errors=[]
    for rnd in exports['after']:
        cfg=configs[rnd['map_id']]
        for row in rnd['rows']:
            previous=old[row['cast_id']];baseline=default_rows.get(row['cast_id'],{})
            for expected,errors in [('manual',manual_errors),('reviewed',reviewed_errors)]:
                if (baseline.get('position_basis')=='manual' if expected=='manual' else baseline.get('confidence')=='reviewed'):
                    if baseline.get('center_plot_percent')!=row['center_plot_percent'] or baseline.get('player_id')!=row['player_id']:errors.append(row['cast_id'])
            a,b=previous['center_plot_percent'],row['center_plot_percent'];distance=None
            if a is not None and b is not None:
                coords=inverse_points([a,b],cfg['minimap']);distance=math.dist(coords[0],coords[1])
            if (a is None)!=(b is None) or (distance is not None and distance>3) or previous.get('basis')!=row.get('basis'):
                changes.append({'cast_id':row['cast_id'],'map_id':rnd['map_id'],'round_num':rnd['round_num'],'native_center_change_px':distance,
                    'before':previous,'after':row,'review_status':'not_independently_reviewed'})
    regressions={label:fixed_regression(store.ROOT,{(r['map_id'],r['round_num']):r for r in rows}) for label,rows in exports.items()}
    for label in ('before','after'):regressions[label]['automatic_only']=False
    collisions=[]
    for rnd in exports['after']:
        ids=[tid for row in rnd['rows'] for tid in row.get('track_ids',[])]
        if len(ids)!=len(set(ids)):collisions.append([rnd['map_id'],rnd['round_num']])
    reasons=['independent_cast_audit_incomplete','changed_cast_source_review_pending','shadow_artifacts_not_published']
    fixed=regressions['after']
    if fixed['selected_center_hits']<14 or fixed['owner_counts'].get('correct',0)<14 or fixed['owner_counts'].get('wrong_or_conflicting',0):reasons.append('corrected_fixed_regression_failed')
    if manual_errors or reviewed_errors or collisions or parameter_errors:reasons.append('compatibility_failed')
    if unique_stop['after_automatic']<=56:reasons.append('unique_stop_coverage_not_above_56')
    for label,rounds in exports.items():store.atomic_json(ROOT/f'omen-smokes-{label}.json',{'rounds':rounds,'shadow_only':True,'default_enabled':False})
    report={'metrics':{label:metrics(label) for label in exports},'per_map_colour':colour_counts,'automatic_unique_stop_casts':unique_stop,'fixed_regression':regressions,
            'manual_position_mismatches':manual_errors,'reviewed_owner_mismatches':reviewed_errors,'track_collisions':collisions,
            'timing_parameter_independence':{'native_casts_checked':checked,'errors':parameter_errors,'legacy_fallback_excluded':True},
            'changes':len(changes),'processing':legacy.read_current(ROOT/'processing-results.json'),
            'rollout':{'enabled':False,'reasons':reasons},'timing_accuracy_ms':None}
    store.atomic_json(ROOT/'four-map-comparison.json',report)
    store.atomic_json(ROOT/'changed-casts.json',{'rows':changes,'scope':'Candidate evidence changes; not independent accuracy labels'})
    return report


if __name__=='__main__':
    r=build();print(json.dumps({k:r[k] for k in ('metrics','automatic_unique_stop_casts','changes','rollout','timing_parameter_independence')}))
