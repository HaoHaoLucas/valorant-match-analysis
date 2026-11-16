"""Frozen local comparison of archived detector/identity candidates; no promotion."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys
import time

from . import store
from .trajectory_stage1 import read, pin, verify_pin, immutable

BASE = store.ROOT/'trajectory/stage1'
RUN = BASE/'closure-20261109/runs/30d250082dff682081fc75432e6e1f626675af3af37ba394549b4f62047b4199'
SPECS = {
    'old54': store.ROOT/'yolo/player-icons-public/v7/candidate-model.json',
    'mixed': store.ROOT/'yolo/player-icons-finetune/b35bdc17056e5d1701b0/candidate-model.json',
    'circle': store.ROOT/'yolo/player-icons-circle-v2/3a73db61272211e53e50/folds/final-all-27/candidate-model.json',
    'detector_candidate': BASE/'experiments/detector-candidate-001/candidate-model.json',
}
THRESHOLDS = {'template': .6, 'resnet18': .4}


def normalize_class(name):
    if '_' not in name:
        return None, None
    side, agent = name.split('_', 1)
    if side not in ('Ally', 'Enemy'):
        return None, None
    return agent.lower().replace('brimstione', 'brimstone'), side


def choose(scores, threshold):
    ranked=sorted(scores.items(),key=lambda p:p[1],reverse=True)
    if (not ranked or ranked[0][0]=='non_player' or ranked[0][1]<threshold or
            len(ranked)>1 and abs(ranked[0][1]-ranked[1][1])<=1e-8):
        return None
    return ranked[0][0]


def bind(agent, roster, colour, teams):
    if agent is None:
        return None
    selected=teams.get(colour.get('label'), [])
    if len(selected)!=1 or any(selected[0] in v and k!=colour.get('label') for k,v in teams.items()):
        return None
    players=[p for p in roster if p['agent']==agent and p['team_uid']==selected[0]]
    return players[0]['player_uid'] if len(players)==1 else None


def predictions_for(frame, method, roster, *, detection_threshold=.25, identity_threshold=None):
    result=[]
    for raw in frame['detections']:
        if raw['score']<detection_threshold:
            continue
        if method=='direct54':
            agent=raw.get('direct_agent')
            if identity_threshold is not None and raw['score']<identity_threshold:
                agent=None
        else:
            agent=choose(raw['scores'][method], identity_threshold if identity_threshold is not None else THRESHOLDS[method])
        result.append(dict(raw, agent=agent,
            uid=bind(agent,roster,raw['colour'],frame['teams'])))
    counts=Counter(r['uid'] for r in result if r['uid'] is not None)
    for row in result:
        if row['uid'] is not None and counts[row['uid']]!=1:
            row['uid']=None
    return result


def score_frame(predictions, reference, roster):
    """Spatial matching is class agnostic; wrong classes cannot become unmatched."""
    from .player_icon_circle_v2 import _match_center, POLICY
    targets=[a for a in reference['annotations'] if a.get('center_readable')]
    unreadable=[a['box'] for a in reference['annotations'] if not a.get('center_readable')]
    center=lambda b: [(b[0]+b[2])/2,(b[1]+b[3])/2]
    tiny=lambda p:dict(box=[p[0]-.5,p[1]-.5,p[0]+.5,p[1]+.5])
    match=_match_center([tiny(center(p['box'])) for p in predictions],
                        [tiny(a['center_px']) for a in targets],limit=POLICY['match_center_px'])
    matched={m['prediction_index'] for m in match['matches']}
    ignored={j for j,p in enumerate(predictions) if j not in matched and any(
        x<=center(p['box'])[0]<=z and y<=center(p['box'])[1]<=w for x,y,z,w in unreadable)}
    c=Counter(tp=match['tp'],fp=match['fp']-len(ignored),fn=match['fn'],masked=len(ignored),frames=1)
    c['targets']=sum(bool(a.get('player_slot')) for a in targets)
    errors=[m['distance_px'] for m in match['matches']]
    findings=[];per_agent=[]
    for m in match['matches']:
        a=targets[m['target_index']]
        if not a.get('player_slot'):
            continue
        expected=roster[a['player_slot']-1];p=predictions[m['prediction_index']]
        c['agent_matched']+=1
        c['agent_assigned']+=p['agent'] is not None
        c['agent_correct']+=p['agent']==expected['agent']
        c['uid_assigned']+=p['uid'] is not None
        c['uid_correct']+=p['uid']==expected['player_uid']
        per_agent.append(dict(agent=expected['agent'],assigned=p['agent'] is not None,
                              correct=p['agent']==expected['agent'],uid_correct=p['uid']==expected['player_uid']))
        if p['agent']!=expected['agent'] or p['uid']!=expected['player_uid']:
            findings.append(dict(expected_agent=expected['agent'],predicted_agent=p['agent'],
                expected_uid=expected['player_uid'],predicted_uid=p['uid'],box=p['box'],distance_px=m['distance_px']))
    for j,p in enumerate(predictions):
        if j not in matched and j not in ignored:
            c['agent_assigned_fp']+=p['agent'] is not None
            c['uid_assigned_fp']+=p['uid'] is not None
    return c,errors,findings,per_agent


def summarize(counts, errors):
    ratio=lambda a,b:a/b if b else None
    return dict(counts,
        detector_precision=ratio(counts['tp'],counts['tp']+counts['fp']),
        detector_recall=ratio(counts['tp'],counts['tp']+counts['fn']),
        fp_per_frame=ratio(counts['fp'],counts['frames']),
        center_median_px=sorted(errors)[len(errors)//2] if errors else None,
        center_p95_px=sorted(errors)[max(0,math.ceil(.95*len(errors))-1)] if errors else None,
        agent_accuracy=ratio(counts['agent_correct'],counts['agent_assigned']),
        agent_coverage=ratio(counts['agent_assigned'],counts['targets']),
        agent_correct_fraction=ratio(counts['agent_correct'],counts['targets']),
        agent_precision_including_fp=ratio(counts['agent_correct'],counts['agent_assigned']+counts['agent_assigned_fp']),
        uid_accuracy=ratio(counts['uid_correct'],counts['uid_assigned']),
        uid_coverage=ratio(counts['uid_assigned'],counts['targets']),
        uid_correct_fraction=ratio(counts['uid_correct'],counts['targets']),
        uid_precision_including_fp=ratio(counts['uid_correct'],counts['uid_assigned']+counts['uid_assigned_fp']))


def prepare(output):
    """Allowlist metadata and video-derived HUD context, never target labels."""
    output=Path(output)
    if output.exists():raise ValueError('Use a new comparison directory')
    output.mkdir(parents=True)
    identity=read(RUN/'identity.json');pre=read(identity['preflight']['path'])
    verify_pin(identity['preflight']);verify_pin(pre['provenance']['selection'])
    selection=read(pre['provenance']['selection']['path'])
    source_root=Path(pre['provenance']['selection']['path']).parent
    frames=[dict(f,image=pin(source_root/f['image_path'])) for f in selection['rows'] if f['kind']=='frame']
    if len(frames)!=100:raise ValueError('Expected 100 reference PTS')
    contexts={};raw_pins=[];artifacts=read(RUN/'frozen-predictions.json')['artifacts']
    for p in RUN.glob('*/*/video-evidence.json'):
        record=pin(p)
        if record not in artifacts:raise ValueError('Raw HUD context absent from frozen receipt')
        e=read(p);raw_pins.append(record)
        if not e['independent_input_audit']['python_file_guard_passed']:raise ValueError('Unaudited HUD context')
        for row in e['diagnostics']:
            detail=row['evidence']
            teams={k:[v['team_uid']] for k,v in detail.get('team_bindings',{}).items()}
            contexts[(e['asset_id'],row['actual_video_ms'])]=teams
    for f in frames:f['teams']=contexts[(f['asset_id'],f['video_ms'])]
    inputs=dict(frames=frames,rosters={v['asset_id']:v['roster'] for v in pre['inference_inputs'].values()},
        sources=dict(models={k:pin(v) for k,v in SPECS.items()},raw_context=raw_pins,
                     preflight=identity['preflight'],reference=pre['provenance']['snapshot'],
                     selection=pre['provenance']['selection']),
        template=pin(BASE/'experiments/identity-import-001/training-manifest.json'),
        resnet=pin(BASE/'experiments/resnet18-candidate-001/candidate.json'),
        sova=pin(BASE/'recognition/20261105/optimization-001/sova-prototypes.json'))
    store.atomic_json(output/'inputs.json',inputs)
    return inputs,pre


def infer(output, *, device='0'):
    import cv2
    import torch
    from .trajectory_stage1_guard import independent_files
    from .trajectory_stage1_video import _load_detector,_colour_evidence
    from .trajectory_stage1_identity import AgentTemplates,CropClassifier
    from .recognition_crops import agent_crop
    from .recognition_suggestions import check_hint
    output=Path(output);inputs,pre=prepare(output);started=time.perf_counter()
    model_pins=[];artifacts=[]
    with independent_files(roots=[store.ROOT.parent/'vct_2026',Path(pre['provenance']['snapshot']['path']).parent],
                           files=[Path(pre['stage0'])/'reviews.json']):
        templates=AgentTemplates(inputs['template']['path'])
        classifier=CropClassifier(Path(inputs['resnet']['path']).parent,device='cuda:0' if device=='0' else device)
        sova=read(inputs['sova']['path'])
        for source in read(inputs['template']['path'])['samples']:verify_pin(dict(path=source['image_path'],sha256=source['image_sha256']))
        model_pins.append(pin(Path(inputs['resnet']['path']).parent/'last.pt'))
        for name,record in inputs['sources']['models'].items():
            verify_pin(record);candidate=read(record['path']);model=_load_detector(candidate)
            model_pins.append(pin(candidate['weights']));rows=[];phase=time.perf_counter()
            for index,f in enumerate(inputs['frames']):
                verify_pin(f['image']);image=cv2.imread(f['image']['path'])
                if image is None:raise ValueError('Missing source image')
                detections=[]
                results=model.predict(image,imgsz=640,conf=.25,iou=.5,agnostic_nms=True,
                                      device=device,max_det=300,verbose=False)
                for result in results:
                    if result.boxes is None:continue
                    for box,score,cid in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
                        h,w=image.shape[:2];a,b,c,d=box=[max(0.,min(w,box[0])),max(0.,min(h,box[1])),max(0.,min(w,box[2])),max(0.,min(h,box[3]))]
                        if c<=a or d<=b:continue
                        crop=image[int(b):math.ceil(d),int(a):math.ceil(c)]
                        if not crop.size:continue
                        label=model.names[int(cid)];agent,side=normalize_class(label)
                        normalized=agent_crop(image,[(a+c)/2,(b+d)/2],max(c-a,d-b))
                        guard=check_hint(normalized['texture_rgb'],'sova',sova)
                        detections.append(dict(box=box,score=score,class_id=int(cid),raw_class=label,
                            direct_agent=agent,direct_side=side,colour=_colour_evidence(crop,ring=True),
                            scores=dict(template=templates.scores(crop),resnet18=classifier.scores(crop)),
                            sova_guard=guard))
                rows.append(dict(id=f['id'],map_id=f['map_id'],asset_id=f['asset_id'],round_num=f['round_num'],
                    video_ms=f['video_ms'],review_group=f['review_group'],teams=f['teams'],detections=detections))
                if (index+1)%25==0:print(name,index+1,flush=True)
            target=output/f'{name}-predictions.json'
            immutable(target,dict(detector=name,metadata=record,frames=rows,
                seconds=time.perf_counter()-phase,device=device))
            artifacts.append(pin(target));del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
    receipt=dict(predictions=artifacts,inputs=pin(output/'inputs.json'),weights=model_pins,
        producer=pin(__file__),python_file_guard_passed=True,
        seconds=time.perf_counter()-started,device=device,
        policy=dict(confidence=.25,nms_iou=.5,agnostic_nms=True,imgsz=640,
                    identity_thresholds=THRESHOLDS,reference_scope='exposed development diagnostics',
                    manual_inputs='video roster and frozen video-derived HUD team context; no RIB',
                    sova='fixed Sova-only appearance guard, receives a constant Sova hypothesis on every crop'))
    immutable(output/'frozen-predictions.json',receipt)
    return receipt


def evaluate(output):
    output=Path(output);frozen=read(output/'frozen-predictions.json')
    verify_pin(frozen['inputs']);verify_pin(frozen['producer'])
    for record in frozen['predictions']+frozen['weights']:verify_pin(record)
    inputs=read(output/'inputs.json');verify_pin(inputs['sources']['reference'])
    references=read(inputs['sources']['reference']['path'])['reviews']['rows']
    predictions={read(p['path'])['detector']:read(p['path'])['frames'] for p in frozen['predictions']}
    rows=[];findings=[];strata=[];agent_rows=[];sova_rows=[]
    for detector,frames in predictions.items():
        methods=['template','resnet18']+(['direct54'] if detector=='old54' else [])
        for method in methods:
            counts=Counter();errors=[];groups=defaultdict(list);by_agent=defaultdict(Counter)
            for f in frames:
                roster=inputs['rosters'][f['asset_id']]
                pred=predictions_for(f,method,roster)
                c,err,issues,per_agent=score_frame(pred,references[f['id']],roster)
                counts.update(c);errors.extend(err);groups[f['map_id']].append((c,err))
                findings.extend(dict(detector=detector,method=method,frame_id=f['id'],**issue) for issue in issues)
                for a in per_agent:
                    by_agent[a['agent']].update(dict(matched=1,assigned=int(a['assigned']),correct=int(a['correct']),uid_correct=int(a['uid_correct'])))
            rows.append(dict(detector=detector,method=method,**summarize(counts,errors)))
            for group,values in groups.items():
                c=Counter();es=[]
                for cc,ee in values:c.update(cc);es.extend(ee)
                strata.append(dict(detector=detector,method=method,map_id=group,
                    scope='training-source diagnostic' if group=='270-m1' else 'development-source diagnostic',**summarize(c,es)))
            agent_rows.extend(dict(detector=detector,method=method,agent=k,**v) for k,v in by_agent.items())
    # All candidates see exactly the same circle-detector crops in this table.
    common_crop=[r for r in rows if r['detector']=='circle']
    # Sova guard is a one-class assistance method, not an invented nine-agent model.
    for detector,frames in predictions.items():
        c=Counter();err=[]
        for f in frames:
            pred=[dict(p,agent='sova' if p['sova_guard']['accepted'] else None,uid=None) for p in f['detections']]
            cc,ee,_,_=score_frame(pred,references[f['id']],inputs['rosters'][f['asset_id']]);c.update(cc);err.extend(ee)
        sova_rows.append(dict(detector=detector,scope='Sova-only positive predictions; full-roster coverage intentionally limited',**summarize(c,err)))
    curves=[]
    for detector,frames in predictions.items():
        for method in ['template','resnet18']+(['direct54'] if detector=='old54' else []):
            grid=(.25,.4,.5,.6,.7,.8,.9) if method!='template' else (.25,.4,.5,.6,.7,.8,.9)
            for threshold in grid:
                c=Counter();es=[]
                for f in frames:
                    if f['map_id']!='274-m2':continue
                    ps=predictions_for(f,method,inputs['rosters'][f['asset_id']],identity_threshold=threshold)
                    cc,ee,_,_=score_frame(ps,references[f['id']],inputs['rosters'][f['asset_id']]);c.update(cc);es.extend(ee)
                curves.append(dict(detector=detector,method=method,identity_threshold=threshold,
                                   scope='274 development threshold diagnostic; not independent acceptance',**summarize(c,es)))
    result=dict(version='stage1-model-comparison-1',reference_frames=len(inputs['frames']),
        frozen_predictions=pin(output/'frozen-predictions.json'),rows=rows,stratified_rows=strata,
        common_circle_crop_identity=common_crop,per_agent=agent_rows,sova_only=sova_rows,curves=curves,
        limitations=['All references were previously exposed; no blind or production acceptance.',
            '270 is training-source diagnostic, 274 is development; external source-video overlap is unverified.',
            'UID scoring is per-frame with common video HUD context and duplicate revocation; no life or trajectory recovery gate.',
            'Single-class YOLO weights have no agent output; only old54 is scored for direct agent labels.',
            'Model thresholds have different score meanings; fixed points and development curves are separate.',
            'Curves only cover detections stored at confidence >=0.25; no low-confidence recall claims.',
            'No weight training, threshold promotion, active-model changes or reference edits.'])
    store.atomic_json(output/'comparison.json',result);store.atomic_json(output/'failures.json',findings)
    pct=lambda v:'未评估' if v is None else f'{v*100:.1f}%'
    lines=['# 头像检测与身份模型统一开发诊断','',
        '100 张相同精确 PTS 截图；预测先冻结，评分后读人工参考。全部是已暴露开发诊断。','',
        '| 检测器 | 身份方法 | 检测精确率 | 检测召回率 | 特工准确率 | 特工覆盖率 | 正确特工/全部目标 | 选手身份准确率 | 选手身份覆盖率 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append('|'+ '|'.join([r['detector'],r['method']]+[pct(r[k]) for k in (
        'detector_precision','detector_recall','agent_accuracy','agent_coverage','agent_correct_fraction','uid_accuracy','uid_coverage')])+'|')
    lines+=['','各方法均采用冻结工作点；分来源结果、阈值曲线、含误检的身份精确率、逐特工损失及 Sova-only 结果见 comparison.json。',
        '模板和 ResNet 的 circle 行使用完全相同的检测裁剪。direct54 保留原始类别，Ally/Enemy 不直接等同本地队伍。','',
        '## 限制','']+['- '+x for x in result['limitations']]
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='0')
    a=p.parse_args();infer(a.output,device=a.device);report=evaluate(a.output)
    print(report['rows'])
