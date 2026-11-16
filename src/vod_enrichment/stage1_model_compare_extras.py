"""Archived old54 inference defaults and fixed Sova-guard combination diagnostics."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

from . import store
from .trajectory_stage1 import read,pin,verify_pin,immutable
from .stage1_model_compare import normalize_class,predictions_for,score_frame,summarize,bind,choose


def hybrid(frame,roster):
    rows=[]
    for p in frame['detections']:
        agent=choose(p['scores']['template'],.6)
        if p['sova_guard']['accepted']:
            agent='sova' if agent in (None,'sova') else None
        rows.append(dict(p,agent=agent,uid=bind(agent,roster,p['colour'],frame['teams'])))
    counts=Counter(p['uid'] for p in rows if p['uid'] is not None)
    for p in rows:
        if p['uid'] is not None and counts[p['uid']]!=1:p['uid']=None
    return rows


def run(root,device='0'):
    import cv2
    from .trajectory_stage1_video import _load_detector,_colour_evidence
    from .trajectory_stage1_guard import independent_files
    root=Path(root);frozen=read(root/'frozen-predictions.json');verify_pin(frozen['inputs'])
    for p in frozen['predictions']:verify_pin(p)
    inputs=read(root/'inputs.json');metadata=inputs['sources']['models']['old54'];verify_pin(metadata)
    started=time.perf_counter();frames=[]
    with independent_files(roots=[store.ROOT.parent/'vct_2026',Path(inputs['sources']['reference']['path']).parent]):
        model=_load_detector(read(metadata['path']))
        for f in inputs['frames']:
            verify_pin(f['image']);image=cv2.imread(f['image']['path']);ds=[]
            for result in model.predict(image,imgsz=640,conf=.20,iou=.5,agnostic_nms=False,device=device,max_det=300,verbose=False):
                for box,score,cid in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
                    h,w=image.shape[:2];a,b,c,d=box=[max(0.,min(w,box[0])),max(0.,min(h,box[1])),max(0.,min(w,box[2])),max(0.,min(h,box[3]))]
                    if c<=a or d<=b:continue
                    import math
                    crop=image[int(b):math.ceil(d),int(a):math.ceil(c)]
                    if not crop.size:continue
                    agent,side=normalize_class(model.names[int(cid)])
                    ds.append(dict(box=box,score=score,direct_agent=agent,direct_side=side,
                        raw_class=model.names[int(cid)],colour=_colour_evidence(crop,ring=True)))
            frames.append(dict(id=f['id'],asset_id=f['asset_id'],map_id=f['map_id'],teams=f['teams'],detections=ds))
    immutable(root/'old54-original-policy-predictions.json',dict(frames=frames,seconds=time.perf_counter()-started,
        policy=dict(confidence=.20,iou=.5,agnostic_nms=False,imgsz=640),model=metadata))
    immutable(root/'additional-frozen.json',dict(predictions=pin(root/'old54-original-policy-predictions.json'),
        base_predictions=pin(root/'frozen-predictions.json'),producer=pin(__file__),
        hybrid_policy='template >=0.6 plus fixed Sova-only guard; contradictory accepted labels abstain; common video HUD binding'))
    # Target annotations enter only after native predictions are persisted.
    verify_pin(inputs['sources']['reference']);refs=read(inputs['sources']['reference']['path'])['reviews']['rows']
    common=read(root/'circle-predictions.json')['frames'];results=[];strata=[]
    for name,rows in [('old54_original_policy',frames),('circle_template_plus_sova',common)]:
        total=Counter();errors=[];groups=defaultdict(list)
        for f in rows:
            roster=inputs['rosters'][f['asset_id']]
            ps=(predictions_for(f,'direct54',roster,detection_threshold=.20) if name=='old54_original_policy' else hybrid(f,roster))
            c,e,_,_=score_frame(ps,refs[f['id']],roster);total.update(c);errors.extend(e);groups[f['map_id']].append((c,e))
        results.append(dict(method=name,**summarize(total,errors)))
        for group,items in groups.items():
            c=Counter();e=[]
            for cc,ee in items:c.update(cc);e.extend(ee)
            strata.append(dict(method=name,map_id=group,**summarize(c,e)))
    result=dict(rows=results,stratified_rows=strata,frozen=pin(root/'additional-frozen.json'),
        scope='Additional exposed-development diagnostics; original-policy rerun and new deterministic combination, no promotion')
    store.atomic_json(root/'additional-comparison.json',result)
    pct=lambda v:'未评估' if v is None else f'{v*100:.1f}%'
    with (root/'report.md').open('a',encoding='utf-8') as out:
        out.write('\n## 原推理参数与已有 Sova 候选的补充诊断\n\n')
        out.write('old54_original_policy 恢复原脚本 conf=0.20、IoU=0.5、分类别 NMS；其余主表采用 conf=0.25、类别无关 NMS。\n\n')
        out.write('circle_template_plus_sova 是本轮新增组合候选：固定模板阈值与已有 Sova 阈值，冲突弃权；未训练、未上线。\n\n')
        out.write('| 方法 | 检测精确率 | 检测召回率 | 特工准确率 | 特工覆盖率 | 正确特工/全部目标 | 选手身份准确率 | 选手身份覆盖率 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n')
        for r in results:out.write('|'+ '|'.join([r['method']]+[pct(r[k]) for k in ('detector_precision','detector_recall','agent_accuracy','agent_coverage','agent_correct_fraction','uid_accuracy','uid_coverage')])+'|\n')
    print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='0')
    a=p.parse_args();run(a.output,a.device)
