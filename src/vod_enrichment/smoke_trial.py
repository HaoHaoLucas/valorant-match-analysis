"""Resumable four-map circular-smoke trial with source-only reference windows."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.parse import quote

from . import store, smoke_yolo
from .smoke_dataset import ROOT, read, sha256

MAPS=('270-m1','270-m2','274-m1','274-m2')
TRIAL=ROOT/'circle-trial'


def freeze(root=store.ROOT, destination=TRIAL):
    from .replay import context
    destination.mkdir(parents=True,exist_ok=True)
    windows=[];rounds=[]
    for mid in MAPS:
        cfg=read(root/'configs'/f'{mid}.json');last=max(r['round_num'] for r in cfg['rounds'])
        selected={1,6,12,13,18,last}
        for rnd in cfg['rounds']:
            rounds.append({'map_id':mid,'round_num':rnd['round_num']})
            if rnd['round_num'] not in selected:continue
            base,_=store.load(mid,rnd['round_num'],root)
            alignment=base['alignment'] if base else rnd['segments']
            ctx=context(mid,rnd['round_num']);asset=store.asset_path(cfg['video']['asset_id'],root)
            windows.append({'id':f'{mid}-r{rnd["round_num"]}', 'map_id':mid,'map_name':ctx['map_name'],
                'round_num':rnd['round_num'],'asset_id':cfg['video']['asset_id'],
                'asset_size':asset.stat().st_size,'asset_mtime_ns':asset.stat().st_mtime_ns,
                'video_url':quote(Path(os.path.relpath(asset,destination)).as_posix(),safe='/.-'),
                'crop':cfg['minimap']['rect'],'homography':cfg['minimap']['homography'],
                'segments':alignment,'config_sha256':sha256(root/'configs'/f'{mid}.json'),
                'players':ctx['players'],'casts':ctx['casts']})
    value={'version':'circle-trial-1','rounds':rounds,'windows':windows,
           'reference_role':'source-only development enumeration, not final holdout',
           'prediction_exposed':False}
    path=destination/'windows.json'
    if path.exists():
        existing=read(path)
        if existing!=value:raise ValueError('Frozen source windows changed; use a new trial directory')
    else:store.atomic_json(path,value)
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    (destination/'reference.html').write_text(page.replace('__DIGEST__',store.digest(value)).replace('__WINDOWS__',json.dumps(value,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    return value


def run(model_path, root=store.ROOT, destination=TRIAL, rounds=None):
    from ultralytics import YOLO
    frozen=freeze(root,destination)
    meta=smoke_yolo.model_metadata(model_path);model=YOLO(meta['weights'])
    selected={(w['map_id'],w['round_num']) for w in frozen['windows']}
    status=read(destination/'run.json') or {'rounds':{},'model_sha256':meta['model_sha256']}
    status.update(pipeline_version=smoke_yolo.VERSION,model_sha256=meta['model_sha256'],
                  reference_status='pending_source_enumeration',reference_window_count=24,
                  acceptance='not_evaluated',started_at=datetime.now(timezone.utc).isoformat())
    for r in frozen['rounds']:
        mid,number=r['map_id'],r['round_num'];key=f'{mid}-r{number}'
        if rounds and key not in rounds:continue
        sealed=(mid,number) in selected
        output=destination/('sealed' if sealed else 'processed')/f'{key}.json'
        try:
            if not sealed:
                # Refresh the upstream path evidence before computing the YOLO
                # input fingerprint. This is offline work, never an API read.
                from .omen_flight import process_round as refresh_omen_paths
                refresh_omen_paths(mid,number,root)
            result=smoke_yolo.process(mid,number,model_path,root,publish=not sealed,model=model,output=output)
            if not sealed:
                from .smoke_instances import process as group_observations
                group_observations(key,root)
            artifact=read(output)
            public={'status':artifact['processing_coverage']['status'],'coverage':artifact['processing_coverage'],
                    'reference_window':sealed,'prediction_visibility':'sealed' if sealed else 'published_candidate'}
            if not sealed:public.update(positions=len(artifact['positions']),tracks=len(artifact['tracks']))
        except Exception as exc:
            public={'status':'failed','reference_window':sealed,'error_type':type(exc).__name__,'reason':str(exc)}
        status['rounds'][key]=public
        status['completed_rounds']=sum(r['status']!='failed' for r in status['rounds'].values())
        status['failed_rounds']=sum(r['status']=='failed' for r in status['rounds'].values())
        status['updated_at']=datetime.now(timezone.utc).isoformat()
        store.atomic_json(destination/'run.json',status)
        print(json.dumps({'round':key,**public},ensure_ascii=False),flush=True)
    return status


def import_reference(path, destination=TRIAL):
    """Freeze complete source references, never silently promote drafts."""
    from math import isfinite
    value=read(path);frozen=read(destination/'windows.json')
    if value.get('windows_digest')!=store.digest(frozen):raise ValueError('Reference windows mismatch')
    if value.get('prediction_exposed') is not False:raise ValueError('Reference must precede viewing predictions')
    rows=value.get('windows',[])
    if {r['id'] for r in rows}!={r['id'] for r in frozen['windows']} or len(rows)!=24:raise ValueError('All 24 complete windows required')
    sources={r['id']:r for r in frozen['windows']}
    for r in rows:
        if r.get('fully_enumerated') is not True or not r.get('reviewer'):raise ValueError('Complete window review required')
        if len({i['id'] for i in r['instances']})!=len(r['instances']):raise ValueError('Duplicate reference instances')
        for instance in r['instances']:
            x,y=instance['center_native'];start,end=instance['video_window_ms'];source=sources[r['id']]
            rx,ry,w,h=source['crop']
            if not all(isfinite(v) for v in (x,y,start,end)) or not(rx<=x<=rx+w and ry<=y<=ry+h and start<=end):raise ValueError('Invalid reference geometry/time')
            if not any(s['video_start_ms']<=start<=end<=s['video_end_ms'] for s in source['segments'] if s['kind']=='live'):raise ValueError('Reference outside one frozen live window')
            if instance.get('cast_id') and instance['cast_id'] not in {c['id'] for c in source['casts']}:raise ValueError('Unknown source cast')
            if instance.get('player_id') and instance['player_id'] not in {p['player_id'] for p in source['players']}:raise ValueError('Unknown source player')
            cast=next((c for c in source['casts'] if c['id']==instance.get('cast_id')),None)
            if cast and cast['ability_id'] not in smoke_yolo.RULES:raise ValueError('Reference cast is not a circular smoke ability')
            if cast and (cast['player_id']!=instance.get('player_id') or cast['ability_id']!=instance.get('ability_id')):raise ValueError('Reference owner/ability mismatch')
    target=destination/'reference-freeze.json'
    if target.exists() and read(target)['reference']!=value:raise ValueError('Reference already frozen; preserve history')
    store.atomic_json(target,{'reference':value,'reference_sha256':store.digest(value),'frozen_at':datetime.now(timezone.utc).isoformat()})


def score_instances(references, predictions):
    """One-to-one space/time matches; fragmentation is counted, not hidden."""
    import math
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    costs=np.full((len(references),len(predictions)),1e6)
    for i,r in enumerate(references):
        for j,p in enumerate(predictions):
            if not p.get('center_native'):continue
            a,b=r['video_window_ms'];c,d=p['source_video_window_ms']
            distance=math.dist(r['center_native'],p['center_native'])
            if max(a,c)<=min(b,d)+100 and distance<=20:costs[i,j]=distance+(1000 if distance>5 else 0)
    pairs=[]
    if costs.size:
        ii,jj=linear_sum_assignment(costs)
        pairs=[(int(i),int(j),float(np.linalg.norm(np.asarray(references[i]['center_native'])-predictions[j]['center_native']))) for i,j in zip(ii,jj) if costs[i,j]<1e6]
    spatial=[p for p in pairs if p[2]<=5]
    errors=[d for i,j,d in pairs]
    result={'reference_instances':len(references),'predicted_instances':len(predictions),
            'spatial_matches_within_5px':len(spatial),'missed_instances':len(references)-len(spatial),
            'false_or_fragmented_instances':len(predictions)-len(spatial),'matched_center_errors_px':errors}
    for key in ('player_id','cast_id'):
        known=[r for r in references if r.get(key)]
        assigned=[(i,j) for i,j,d in spatial if references[i].get(key) and predictions[j].get(key)]
        unmatched_assigned=sum(bool(p.get(key)) for j,p in enumerate(predictions) if j not in {j for i,j,d in spatial})
        result[key]={'readable_references':len(known),'automatic_assignments':len(assigned)+unmatched_assigned,
                     'assigned_readable_references':len(assigned),
                     'correct':sum(references[i][key]==predictions[j][key] for i,j in assigned),
                     'unreadable_references':len(references)-len(known)}
    return result


def evaluate(root=store.ROOT,destination=TRIAL):
    import numpy as np
    from . import smoke_artifacts,smoke_locations,smoke_instances
    from .replay import context
    frozen=read(destination/'reference-freeze.json')
    if not frozen or store.digest(frozen['reference'])!=frozen['reference_sha256']:raise ValueError('Complete source reference must be frozen before opening sealed predictions')
    # Validate source identity BEFORE opening or publishing any sealed predictions.
    sources=read(destination/'windows.json')
    if frozen['reference'].get('windows_digest')!=store.digest(sources):raise ValueError('Frozen reference windows mismatch')
    for source in sources['windows']:
        cfg_path=root/'configs'/f'{source["map_id"]}.json'
        if sha256(cfg_path)!=source['config_sha256']:raise ValueError('Frozen source config changed')
        asset=store.asset_path(source['asset_id'],root);stat=asset.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(source['asset_size'],source['asset_mtime_ns']):raise ValueError('Frozen source video changed')
        payload,_=store.load(source['map_id'],source['round_num'],root)
        if payload is None or payload['alignment']!=source['segments']:raise ValueError('Frozen source alignment changed')
    outputs=[]
    for window in frozen['reference']['windows']:
        artifact=read(destination/'sealed'/f'{window["id"]}.json')
        if not artifact:raise ValueError(f'Missing processed reference window: {window["id"]}')
        run_status=read(destination/'run.json')
        if not run_status or artifact['model_sha256']!=run_status['model_sha256']:raise ValueError('Sealed prediction model mismatch')
        mid,number=artifact['map_id'],artifact['round_num']
        if window['id']!=f'{mid}-r{number}':raise ValueError('Sealed prediction window mismatch')
        # Publish through the same version/manual-conflict checks as normal rounds.
        smoke_artifacts.write(mid,number,artifact,root)
        smoke_instances.process(window['id'],root)
        payload,_=store.load(mid,number,root)
        automatic=dict(payload,smoke_positions=artifact['positions'])
        # Never grade manual corrections as automatic model results.
        rows,_=smoke_locations.derive(automatic|context(mid,number))
        outputs.append({'id':window['id'],**score_instances(window['instances'],rows['rows']),
                        'coverage':artifact['processing_coverage']})
    total={k:sum(r[k] for r in outputs) for k in ('reference_instances','predicted_instances','spatial_matches_within_5px','missed_instances','false_or_fragmented_instances')}
    ratio=lambda a,b:a/b if b else None
    total['position_recall']=ratio(total['spatial_matches_within_5px'],total['reference_instances'])
    errors=[v for r in outputs for v in r['matched_center_errors_px']]
    total['matched_center_p95_px']=float(np.percentile(errors,95)) if errors else None
    for key in ('player_id','cast_id'):
        counts={k:sum(r[key][k] for r in outputs) for k in ('readable_references','automatic_assignments','assigned_readable_references','correct','unreadable_references')}
        total[key]=counts|{'accuracy':ratio(counts['correct'],counts['automatic_assignments']),
                           'coverage':ratio(counts['assigned_readable_references'],counts['readable_references'])}
    result={'version':'circle-trial-evaluation-1','role':'development_diagnostic_not_final_acceptance',
            'attribution_policy_version':smoke_locations.OMEN_POLICY,
            'reference_sha256':frozen['reference_sha256'],'totals':total,'windows':outputs,
            'notes':['Fragmented predictions count separately','Unknown reference ownership excluded from ownership denominator and counted separately',
                     'P95 uses space/time matched detections, misses reported separately'], 'production_promoted':False}
    store.atomic_json(destination/'evaluation.json',result)
    return result


def report(root=store.ROOT,destination=TRIAL):
    """Operational report only; never read sealed reference predictions."""
    from collections import Counter
    from . import smoke_artifacts, smoke_locations
    from .replay import context
    frozen=read(destination/'windows.json');status=read(destination/'run.json')
    if not frozen or not status:raise ValueError('Run the trial before reporting')
    rows=[];issues=[]
    for item in frozen['rounds']:
        mid,number=item['map_id'],item['round_num'];key=f'{mid}-r{number}'
        recorded=status['rounds'].get(key,{'status':'not_processed'})
        row={'id':key,**recorded}
        if recorded.get('prediction_visibility')=='published_candidate':
            artifact=read(destination/'processed'/f'{key}.json')
            base,_=store.load(mid,number,root)
            cfg=read(root/'configs'/f'{mid}.json')
            if (not artifact or not base or artifact['model_sha256']!=status['model_sha256']
                    or artifact['input_digest']!=smoke_artifacts.signature(base,cfg,root)):
                row['status']='stale'
            else:
                # Count automatic output only, not user corrections.
                ctx=context(mid,number)
                locations,_=smoke_locations.derive(dict(base,smoke_positions=artifact['positions'])|ctx)
                row['automatic_owners']=sum(bool(r['player_id']) for r in locations['rows'])
                row['automatic_specific_casts']=sum(bool(r['cast_id']) for r in locations['rows'])
                row['instance_grouping_status']=locations['instance_grouping']['status']
                row['instance_candidates']=locations['instance_count'] if locations['instance_grouping']['status']=='available' else None
                row['existing_omen_paths']=artifact.get('existing_omen_paths',{})
                if any(p['agent']=='omen' for p in ctx['players']) and row['existing_omen_paths'].get('status')!='processed':
                    issues.append({'round':key,'kind':'omen_path_evidence_unavailable',
                                   'status':row['existing_omen_paths'].get('status','not_processed')})
                row['preparation_casts_outside_video']=artifact.get('preparation_casts_outside_video',[])
                row['replay_url']=f'http://127.0.0.1:5173/?view=replay&map={mid}&round={number}'
        coverage=row.get('coverage',{})
        if row['status']!='processed':issues.append({'round':key,'kind':row['status'],
            'reason':row.get('reason'),'invalid_frames':coverage.get('invalid_frames',{}),
            'undecoded_windows_ms':coverage.get('undecoded_windows_ms',[])})
        if (coverage.get('max_alignment_error_ms') or 0)>250:
            issues.append({'round':key,'kind':'coarse_alignment_retained',
                           'reason':'Uncertainty retained; Omen time-unique/path policy has no 250ms hard gate',
                           'max_alignment_error_ms':coverage['max_alignment_error_ms']})
        if row.get('preparation_casts_outside_video'):
            issues.append({'round':key,'kind':'preparation_casts_outside_video',
                           'cast_ids':row['preparation_casts_outside_video']})
        rows.append(row)
    maps=[]
    for mid in MAPS:
        group=[r for r in rows if r['id'].startswith(mid+'-')]
        maps.append({'map_id':mid,'rounds':len(group),'statuses':dict(Counter(r['status'] for r in group)),
                     'published_candidate_positions':sum(r.get('positions',0) for r in group if r['status'] in {'processed','partial'}),
                     'automatic_owners':sum(r.get('automatic_owners',0) for r in group),
                     'automatic_specific_casts':sum(r.get('automatic_specific_casts',0) for r in group)})
        maps[-1]['instance_grouped_rounds']=sum(r.get('instance_candidates') is not None for r in group)
        maps[-1]['grouped_instance_candidates']=sum(r.get('instance_candidates') or 0 for r in group)
    if sum(m['published_candidate_positions'] for m in maps) and not sum(m['automatic_owners'] for m in maps):
        issues.append({'kind':'no_automatic_identity_assignments','scope':'72 published development rounds',
                       'reason':'No valid evidence chain established an owner; candidate events are not assignments'})
    result={'version':'circle-trial-report-1','generated_at':datetime.now(timezone.utc).isoformat(),
            'current_pipeline_version':smoke_yolo.VERSION,
            'current_public_rounds':sum(not r.get('reference_window') and r['status'] in {'processed','partial'} for r in rows),
            'stale_public_rounds':sum(not r.get('reference_window') and r['status']=='stale' for r in rows),
            'attribution_policy_version':smoke_locations.OMEN_POLICY,
            'model_sha256':status['model_sha256'],'maps':maps,'rounds':rows,
            'reference_status':'frozen' if (destination/'reference-freeze.json').exists() else 'pending_source_enumeration',
            'accuracy_metrics':None,'sealed_predictions_read':False,'production_promoted':False,
            'notes':['Candidate position records are not unique verified smoke instances',
                     'Public counts exclude 24 sealed reference windows',
                     'Partial coverage is not smoke absence; sampling frame counts are not duration fractions']}
    store.atomic_json(destination/'report.json',result)
    store.atomic_json(destination/'issues.json',{'issues':issues,'model_accuracy_errors':'pending_complete_reference'})
    lines=['# 四图圆形烟区试跑','',
           '当前为开发候选产物。24 个核验回合预测继续封存；完整参考尚未导入时，不报告召回率、准确率或中心误差。','',
           f"当前流程 {smoke_yolo.VERSION}：公开回合中 {result['current_public_rounds']} 个产物有效，{result['stale_public_rounds']} 个旧产物过期待重跑。以下归属仅统计有效产物。",'',
           '| 地图 | 配置回合 | 覆盖完整 | 部分覆盖 | 失败/其他 | 已公开位置记录 | 自动施放者 | 自动具体条目 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in maps:
        c=m['statuses'];other=m['rounds']-c.get('processed',0)-c.get('partial',0)
        lines.append(f"| {m['map_id']} | {m['rounds']} | {c.get('processed',0)} | {c.get('partial',0)} | {other} | {m['published_candidate_positions']} | {m['automatic_owners']} | {m['automatic_specific_casts']} |")
    lines += ['', '位置记录可能包含误检和轨迹碎片，不能当作已验证的烟实例数量。归属数字仅覆盖已公开的 72 回合。', '',
              '已完成实例整理的回合先按实例归属，其余回合保留原位置记录。[首批六回合实例整理](instance-pilot.md)。', '',
              '[2026-10-18 追踪、布局与路径修复比较](pipeline-repair-20261018/report.md)。','',
              '[完整回合源视频参考页](reference.html) · [逐回合状态与视频入口](report.json) · [问题清单](issues.json)', '',
              '参考页填写核验者，逐回合列出圆形烟区的原生中心和可见区间；能判断时填写施放者与具体条目，否则留空并说明原因。看完该回合全部可用区间后确认并保存，最后导出 circle-source-reference.json。', '',
              '优先检查时间对齐与归属证据是否可用；当前单类模型不能提供未展开装置/标记类别，烟笼漏检仍需完整参考测量。不得根据单帧指标宣称本流程通过。','']
    (destination/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['freeze','run','import-reference','evaluate','report'])
    p.add_argument('--model',type=Path,default=ROOT/'body-pilot/body-model.json');p.add_argument('--rounds',nargs='+')
    p.add_argument('--reference',type=Path)
    args=p.parse_args()
    if args.command=='freeze':
        value=freeze();print({'rounds':len(value['rounds']),'reference_windows':len(value['windows'])})
    elif args.command=='run':run(args.model,rounds=args.rounds)
    elif args.command=='evaluate':print(json.dumps(evaluate(),ensure_ascii=False,indent=2))
    elif args.command=='report':print(json.dumps(report()['maps'],ensure_ascii=False))
    else:
        if not args.reference:p.error('--reference required')
        import_reference(args.reference)


if __name__=='__main__':main()
