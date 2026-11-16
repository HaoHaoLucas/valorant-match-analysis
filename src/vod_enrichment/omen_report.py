"""Audit every requested round; fragment counts are not smoke recall or accuracy."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import omen_flight, omen_smoke
from .replay import context
from .store import ROOT, atomic_json, attributed_base, digest, load, round_dir, visual_base


def smoke_counts(data):
    groups={}
    for item in data.get('utility_instances',[]):
        attr=item.get('attribution') or {}
        if item.get('category')=='smoke' and item.get('geometry_frames'):
            groups.setdefault(attr.get('group_id') or item['id'],[]).append(item)
    count=Counter(visual_smoke_groups=len(groups))
    for members in groups.values():
        attrs=[u.get('attribution') or {} for u in members]
        states={a.get('status','unknown') for a in attrs}
        identities={(u.get('player_id'),u.get('ability_id')) for u in members}
        resolved=(states<={'inferred','reviewed'} and len(identities)==1
                  and all(u.get('player_id') and u.get('ability_id') for u in members))
        count['attributed_smoke_groups']+=resolved
        count['ambiguous_smoke_groups']+=not resolved and ('ambiguous' in states or len(identities)>1)
        count['unknown_smoke_groups']+=not resolved and 'ambiguous' not in states and len(identities)==1
        if not resolved:
            continue
        count['omen_smoke_groups']+=members[0]['ability_id']=='dark-cover'
        animation=all(a.get('features',{}).get('omen_flight') for a in attrs)
        count['animation_attributed_smoke_groups']+=bool(animation)
        count['animation_exact_cast_groups']+=bool(animation and len({u.get('cast_id') for u in members})==1
                                                   and all(u.get('cast_id') for u in members))
        count['confirmed_smoke_groups']+=all(u['quality']['status']=='confirmed' and u['active_intervals'] for u in members)
    return dict(count)


def build(root=ROOT,maps=None):
    maps=maps or sorted(omen_flight.DEVELOPMENT_MAPS)
    if set(maps)-omen_flight.DEVELOPMENT_MAPS:
        raise ValueError('Holdout predictions are excluded from the development audit')
    report={'version':'omen-report-1','maps':{},'rounds':[],'totals':{},'errors':[],
            'acceptance':'pending_independent_reference','attribution_accuracy':None,'recall':None,
            'definitions':{'path_fragments':'Observed contiguous animation fragments; not unique smoke instances',
                           'linked_casts':'Distinct raw RIB cast IDs supported by one or more attributed paths',
                           'animation_attributed_smoke_groups':'Deduplicated observed footprints attributed using animation',
                           'rib_omen_casts':'Raw RIB records, not a ground-truth visible smoke denominator'},
            'limitations':['Arrival is not activation','Grey footprint is not verified obstruction',
                           'Native frame intervals do not remove video-to-round alignment error',
                           'Missing detection is not evidence that a smoke did not exist',
                           '272-m1 remains held out; this report is not independent acceptance']}
    all_counts=Counter();auto_total=Counter();corrected_total=Counter()
    for mid in maps:
        config=json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        counts=Counter(rounds_expected=len(config['rounds']));auto=Counter();corrected=Counter()
        for rnd in config['rounds']:
            n=rnd['round_num'];directory=round_dir(mid,n,root)
            row={'map_id':mid,'round_num':n,'status':'not_processed'}
            try:
                if not (directory/'automatic.json').exists():
                    report['rounds'].append(row);continue
                automatic=json.loads((directory/'automatic.json').read_text(encoding='utf-8'))
                base=visual_base(automatic,directory)
                flight=omen_flight.read_overlay(mid,n,config,base,root)
                row['status']=flight['status']
                if flight['status']!='processed':
                    report['rounds'].append(row);continue
                counts['rounds_processed']+=1
                row.update(rib_omen_casts=flight['coverage']['rib_omen_casts'],path_fragments=len(flight['records']),
                           inferred_path_fragments=sum(d['association']['status']=='inferred' for d in flight['records']),
                           ambiguous_path_fragments=sum(d['association']['status']=='ambiguous' for d in flight['records']),
                           unknown_path_fragments=sum(d['association']['status']=='unknown' for d in flight['records']),
                           linked_casts=len({d['cast_id'] for d in flight['diagnostics'] if d.get('cast_id')}),
                           path_samples=sum(len(d['samples']) for d in flight['records']),
                           observed_arrivals=flight['coverage']['observed_arrivals'],
                           palette=flight['calibration']['status'],fingerprint=flight['fingerprint'])
                endpoint_path=directory/'omen-endpoints.json'
                endpoints=json.loads(endpoint_path.read_text(encoding='utf-8')) if endpoint_path.exists() else {}
                current=(endpoints.get('fingerprint')==omen_smoke.input_fingerprint(flight,config)
                         and endpoints.get('alignment_version')==digest(base['alignment']))
                row['endpoint_status']='processed' if current else 'stale_or_missing'
                counts['endpoint_rounds_current' if current else 'endpoint_rounds_missing_or_stale']+=1
                if current:
                    row['endpoint_outcomes']=dict(Counter(r['status'] for r in endpoints['records']))
                    row['observed_footprints']=sum(r['status']=='observed' for r in endpoints['records'])
                    row['endpoint_unknown']=sum(r['status']!='observed' for r in endpoints['records'])
                    row['footprints_without_owner']=sum(r['status']=='observed' and not r.get('identity',{}).get('player_id')
                                                        for r in endpoints['records'])
                    paths={p['id']:p for p in flight['records']}
                    row['endpoint_review']=[{'path_id':r['path_id'],'status':r['status'],
                        'reason':r.get('reason') or ('Footprint observed; identity unresolved' if not r.get('identity',{}).get('player_id') else 'Identity inferred; activity and accuracy unverified'),
                        'identity':r.get('identity'),'evidence':(r.get('evidence') or paths[r['path_id']]['evidence'])[:2],
                        'candidate_cast_ids':paths[r['path_id']]['association']['candidate_cast_ids']}
                        for r in endpoints['records']]
                attributed=attributed_base(base,directory)
                data,history=load(mid,n,root)
                row['automatic']=smoke_counts(attributed)
                row['corrected']=smoke_counts(data)
                row['manual_revisions']=len(history)
                people={p['player_id']:p for p in context(mid,n)['players']}
                row['animation_instances']=[{'id':u['id'],'player_id':u['player_id'],
                    'player':people[u['player_id']]['name'],'team':people[u['player_id']]['team'],
                    'cast_id':u['cast_id'],'path_id':u['attribution']['features']['omen_flight']['path_id'],
                    'evidence':u['attribution']['evidence'][:1],'active_intervals':u['active_intervals']}
                    for u in data['utility_instances'] if u.get('geometry_frames') and u.get('player_id')
                    and (u.get('attribution') or {}).get('features',{}).get('omen_flight')]
                auto.update(row['automatic']);corrected.update(row['corrected'])
                counts.update({k:v for k,v in row.items() if type(v) is int and k not in {'round_num','manual_revisions'}})
            except (OSError,ValueError,KeyError,TypeError) as exc:
                row.update(status='error',reason=str(exc));report['errors'].append({'map_id':mid,'round_num':n,'reason':str(exc)})
            report['rounds'].append(row)
        counts['rounds_missing_or_stale']=counts['rounds_expected']-counts['rounds_processed']
        report['maps'][mid]={**dict(counts),'automatic':dict(auto),'corrected':dict(corrected)}
        all_counts.update(counts);auto_total.update(auto);corrected_total.update(corrected)
    report['totals']={**dict(all_counts),'automatic':dict(auto_total),'corrected':dict(corrected_total)}
    report['digest']=digest(report)
    return report


def write_report(path,root=ROOT,maps=None):
    report=build(root,maps);atomic_json(path,report)
    lines=['# Omen 原视频动画与烟体覆盖报告','',
           '| 地图 | 回合 | RIB Omen记录 | 路径片段 | 关联施放ID | 已观测到达 | 有归属烟体实例 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for mid,r in report['maps'].items():
        lines.append(f"| {mid} | {r.get('rounds_processed',0)}/{r['rounds_expected']} | {r.get('rib_omen_casts',0)} | {r.get('path_fragments',0)} | {r.get('linked_casts',0)} | {r.get('observed_arrivals',0)} | {r['automatic'].get('animation_attributed_smoke_groups',0)} |")
    lines+=['','自动结果与人工修正后结果、逐回合未知项及原视频证据见同名 JSON。',
            f"烟体阶段当前有效 {report['totals'].get('endpoint_rounds_current',0)} 回合，旧版或缺失 {report['totals'].get('endpoint_rounds_missing_or_stale',0)} 回合。",
            '轨迹片段不可计作独立烟实例，RIB 记录数也不是视觉召回率分母。',
            '到达、烟体可见、生效分别处理；未建立独立参考，准确率和研究精度保持未验收。',
            '272-m1 未进入开发或本报告。']
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps',nargs='+',default=sorted(omen_flight.DEVELOPMENT_MAPS))
    parser.add_argument('--output',type=Path,default=ROOT/'reports/omen-coverage.json')
    args=parser.parse_args();result=write_report(args.output,maps=args.maps)
    print(json.dumps({'totals':result['totals'],'errors':result['errors']},ensure_ascii=False))
