"""Frozen validation inventory and reproducible reports; missing labels never count as passes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .replay import context
from .store import ROOT,atomic_json,digest,load,round_dir


def prepare_reference(root: Path = ROOT):
    path=root/'validation/reference.jsonl'
    if path.exists():return path
    rows=[];selected=[];casts=[]
    for mid in ('274-m1','274-m2'):
        config=json.loads((root/'configs'/f'{mid}.json').read_text())
        last=len(config['rounds'])
        # Fixed strata chosen before scoring, including both halves and final rounds.
        rounds=[1,2,5,8,12,13,14,17,20,last]
        for n in rounds:
            ctx=context(mid,n);rnd=config['rounds'][n-1]
            selected.append({'map_id':mid,'round_num':n,'strata':['first_half' if n<=12 else 'second_half','boundary' if n in (1,12,13,last) else 'middle']})
            for fraction in (.05,.25,.5,.75,.95):
                at=round(ctx['action_end_ms']*fraction,3)
                for p in ctx['players']:
                    rows.append({'id':f"{mid}-r{n}-{p['player_id']}-{fraction}",'kind':'ultimate','map_id':mid,'round_num':n,
                        'player_id':p['player_id'],'action_ms':at,'video_ms':rnd['anchor_video_ms']+at,
                        'asset_id':config['video']['asset_id'],'status':'pending','readable':None,
                        'points':None,'required':None,'annotation_action_ms':None,'annotation_video_ms':None,
                        'annotator':None,'review_seconds':None,'note':None})
            casts.extend((mid,n,c) for c in ctx['casts'])
    for category,minimum in [('smoke',30),('wall',10)]:
        candidates=[c for c in casts if c[2]['category']==category]
        for i in range(minimum):
            source=candidates[round(i*(len(candidates)-1)/max(1,minimum-1))] if candidates else None
            mid,n,cast=source if source else (None,None,None)
            rows.append({'id':f'reference-{category}-{i+1}','kind':category,'map_id':mid,'round_num':n,
                         'cast_cue_id':cast['id'] if cast else None,'player_id':cast['player_id'] if cast else None,
                         'ability_id':cast['ability_id'] if cast else None,'status':'pending','readable':None,
                         'utility_instance_id':None,'geometry':None,'center':None,'active_intervals':None,
                         'geometry_action_ms':None,'annotator':None,'review_seconds':None,'note':None})
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    atomic_json(root/'validation/inventory.json',{'seed':'fixed-strata-20260921','selected_rounds':selected,
        'reference_sha256':digest(rows),'required':{'rounds':20,'ultimate':1000,'smoke':30,'wall':10},
        'independence':'Do not copy automatic or corrected predictions into reference labels. Calibration on series 270 only.',
        'pending_strata_verification':['occlusion','simultaneous casts','wall toggles'],
        'reference_status':'unannotated'})
    return path


def percentile(values,p=.95):
    if not values:return None
    ordered=sorted(values);return ordered[max(0,math.ceil(len(ordered)*p)-1)]


def contour(shape):
    if shape['kind']=='circle':
        x,y=shape['center'];r=shape['radius']
        return [(x+r*math.cos(i*math.pi/180),y+r*math.sin(i*math.pi/180)) for i in range(360)]
    points=shape['points'];edges=list(zip(points,points[1:]))
    if shape['kind']=='polygon':edges.append((points[-1],points[0]))
    result=[]
    for a,b in edges:
        count=max(1,math.ceil(math.dist(a,b)/.1))
        result.extend((a[0]+(b[0]-a[0])*i/count,a[1]+(b[1]-a[1])*i/count) for i in range(count+1))
    return result


def shape_error(a,b):
    # Symmetric sampled Hausdorff; sampling resolution is reported with the result.
    aa,bb=contour(a),contour(b)
    return max(max(min(math.dist(p,q) for q in bb) for p in aa),max(min(math.dist(p,q) for q in aa) for p in bb))


def score_reference(references,artifacts):
    result={'reference_rows':len(references),'pending':0,'unreadable':0,'invalid_annotations':0,
            'ultimate':{'readable':0,'correct':0,'unknown_predictions':0},
            'smoke':{'readable':0,'missing':0,'center_errors_percent':[],'contour_errors_percent':[],'time_errors_ms':[]},
            'wall':{'readable':0,'missing':0,'line_errors_percent':[],'endpoint_errors_percent':[],'time_errors_ms':[]},
            'manual_seconds':0}
    for row in references:
        if row.get('status')=='pending':result['pending']+=1;continue
        if row.get('readable') is False:result['unreadable']+=1;continue
        if row.get('status')!='annotated' or row.get('readable') is not True or not row.get('annotator'):
            result['invalid_annotations']+=1;continue
        result['manual_seconds']+=max(0,row.get('review_seconds') or 0)
        data=artifacts.get((row['map_id'],row['round_num']))
        metric=result[row['kind']]
        if row['kind']=='ultimate':
            at=row.get('annotation_action_ms')
            if at is None or row.get('points') is None or row.get('required') is None:
                result['invalid_annotations']+=1;continue
            metric['readable']+=1
            pred=next((r for r in (data or {}).get('ultimate_timeline',[]) if r['player_id']==row['player_id'] and r['start_ms']<=at<r['end_ms']),None)
            if pred is None or pred.get('points') is None or pred['quality']['status']=='unknown':metric['unknown_predictions']+=1
            elif pred['points']==row['points'] and pred['required']==row['required']:metric['correct']+=1
        else:
            at=row.get('geometry_action_ms');truth=row.get('geometry');intervals=row.get('active_intervals')
            if at is None or truth is None or not intervals:
                result['invalid_annotations']+=1;continue
            metric['readable']+=1
            pred=next((r for r in (data or {}).get('utility_instances',[]) if r['id']==row.get('utility_instance_id')),None)
            frame=next((f for f in (pred or {}).get('geometry_frames',[]) if f['action_ms']<=at<f['valid_until_ms']),None)
            if frame is None or len(pred['active_intervals'])!=len(intervals):metric['missing']+=1;continue
            key='contour_errors_percent' if row['kind']=='smoke' else 'line_errors_percent'
            metric[key].append(shape_error(truth,frame['geometry']))
            if row['kind']=='smoke':
                center=frame['geometry'].get('center')
                if row.get('center') is not None and center is not None:metric['center_errors_percent'].append(math.dist(row['center'],center))
            elif truth['kind']=='polyline' and frame['geometry']['kind']=='polyline':
                a,b=truth['points'],frame['geometry']['points']
                metric['endpoint_errors_percent'].append(min(max(math.dist(a[0],b[0]),math.dist(a[-1],b[-1])),max(math.dist(a[0],b[-1]),math.dist(a[-1],b[0]))))
            metric['time_errors_ms'].append(max(abs(a[k]-b[k]) for a,b in zip(sorted(intervals,key=lambda x:x['start_ms']),sorted(pred['active_intervals'],key=lambda x:x['start_ms'])) for k in ('start_ms','end_ms')))
    u=result['ultimate'];u['integer_accuracy']=u['correct']/u['readable'] if u['readable'] else None
    for name in ('smoke','wall'):
        metric=result[name]
        for key,values in list(metric.items()):
            if isinstance(values,list):metric[f'p95_{key}']=percentile(values)
    result['acceptance']='not_evaluated' if result['pending'] or result['invalid_annotations'] else 'requires_threshold_and_coverage_review'
    return result


def report(root: Path = ROOT):
    path=prepare_reference(root)
    refs=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    automatic={};corrected={};coverage=[]
    for config_path in sorted((root/'configs').glob('*.json')):
        config=json.loads(config_path.read_text());mid=config['map_id']
        for rnd in config['rounds']:
            n=rnd['round_num'];directory=round_dir(mid,n,root);p=directory/'automatic.json'
            if not p.exists():coverage.append({'map_id':mid,'round_num':n,'status':'unprocessed'});continue
            try:
                base=json.loads(p.read_text(encoding='utf-8'));data,history=load(mid,n,root)
                automatic[mid,n]=base;corrected[mid,n]=data
                coverage.append({'map_id':mid,'round_num':n,**data['coverage'],'correction_revisions':len(history),
                                 'generation':data['generation'],'automatic_sha256':digest(base),'corrected_sha256':digest(data)})
            except (ValueError,OSError,KeyError) as exc:
                coverage.append({'map_id':mid,'round_num':n,'status':'corrupt','error':str(exc)})
    player_ms=sum(r.get('action_duration_ms',0)*r.get('expected_players',10) for r in coverage)
    readable_ms=sum(r.get('action_duration_ms',0)*r.get('expected_players',10)*r.get('readable_player_time_fraction',0) for r in coverage)
    inventory={
        'ultimate_observation_segments':sum(len(d['ultimate_timeline']) for d in automatic.values()),
        'visual_shape_proposals':sum(bool(u['geometry_frames']) for d in automatic.values() for u in d['utility_instances']),
        'rib_cast_cues':sum(u.get('cast_id') is not None for d in automatic.values() for u in d['utility_instances']),
        'utilities_with_activation_intervals':sum(bool(u['active_intervals']) for d in corrected.values() for u in d['utility_instances']),
        'confirmed_utility_instances':sum(u['quality']['status']=='confirmed' for d in corrected.values() for u in d['utility_instances']),
        'detector_player_time_fraction':readable_ms/player_ms if player_ms else None,
        'manual_readable_time_fraction':None,
    }
    result={'status':'NOT_ACCEPTED','reference_sha256':digest(refs),'expected_rounds':len(coverage),
            'processed_rounds':len(automatic),'targets':{'ultimate_accuracy':.99,'event_time_p95_ms':100,'spatial_p95_percent':.5},
            'inventory':inventory,
            'automatic':score_reference(refs,automatic),'corrected':score_reference(refs,corrected),
            'coverage':coverage,'geometry_error_sampling_step_percent':.1,
            'timing_policy':{'event_clock':'raw_rib_action_ms','rewrite_rib_events':False,
                             'ultimate_state_clock':'observed_hud_mapped_to_rib_timeline',
                             'hud_animation_used_as_alignment_truth':False,'fixed_smoke_delay_ms':None,
                             'cast_to_activation_difference':'observed difference including deployment and alignment uncertainty'},
            'limitations':['Independent human reference labels are pending; no measured 99% / 0.1 s / 0.5% claim.',
                           'Smoke/wall detections are proposals; cast associations and activation intervals need review.',
                           'Clock-based alignment is coarse; same-layout replays and intra-round pauses require verification.',
                           'Readable-time coverage is detector availability, not manually established readable ground truth.']}
    atomic_json(root/'reports/quality.json',result)
    text=f"# VOD 补充数据质量报告\n\n状态：未通过验收。已处理 {len(automatic)} / {len(coverage)} 个回合。\n\n"
    text+=f"独立参考清单：{len(refs)} 条；待标注 {result['automatic']['pending']} 条。自动结果与修正后结果单独保存在 quality.json。\n\n"
    if inventory['detector_player_time_fraction'] is not None:
        text+=f"十人行动时段的检测器可读覆盖率：{inventory['detector_player_time_fraction']:.1%}（不是人工判定可读率或准确率）。形状候选 {inventory['visual_shape_proposals']} 条，RIB 施放线索 {inventory['rib_cast_cues']} 条；已有生效区间的技能 {inventory['utilities_with_activation_intervals']} 个，已确认技能 {inventory['confirmed_utility_instances']} 个。\n\n"
    text+="当前结果均为候选或未知。大招整数准确率、事件时间误差、烟中心/轮廓与墙线/端点误差尚无独立实测值。不能将识别器分数作为准确率。\n\n"
    text+="击杀与施放以 RIB 原始行动时间为准。HUD 动画时差不用于重写事件或作为对齐真值；烟墙施放与生效分别记录，不统一扣除 1 秒。\n\n"
    text+="复现：`.venv-vod\\Scripts\\python.exe -m src.vod_enrichment.quality report`。参考标注位于 `validation/reference.jsonl`；缺失与无法判读的样本必须保留。\n"
    (root/'reports/quality.md').write_text(text,encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','processed_rounds','expected_rounds')}),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','report']);args=parser.parse_args()
    if args.command=='prepare':print(prepare_reference())
    else:report()
