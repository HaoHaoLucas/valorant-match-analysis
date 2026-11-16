"""Compute release metrics from frozen source-only references, never asserted totals.

References enumerate every readable smoke instance in each declared window.
Each reference carries a native-pixel center, agent, source window and nullable
cast_id. An unknown cast is excluded only from exact-cast denominators.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from . import store
from .smoke_dataset import ROOT, read, sha256
from .smoke_registry import RULES

AGENTS=sorted({r.agent for r in RULES.values()})
VERSION='smoke-evaluation-1'
SCENARIOS={'simultaneous','consecutive_same_point','opposing_same_agent','reactivation',
           'occlusion','broadcast_cut','preparation_deployment'}


def freeze_reference(source,root=ROOT):
    reference=read(source)
    if not reference or reference.get('prediction_exposed') is not False or not reference.get('reviewer') or reference.get('reviewer_type') not in {'human','assistant_visual_review'}:
        raise ValueError('References require a named source-only reviewer')
    rows=reference.get('instances',[]);windows=reference.get('windows',[])
    if not rows or not windows or not all(w.get('fully_enumerated') is True for w in windows):
        raise ValueError('Reference must enumerate complete source windows, not prediction-selected positives')
    ids=set();instances=set()
    for r in rows:
        if r.get('reference_id') in ids or not r.get('reference_id'):raise ValueError('Unique reference IDs required')
        ids.add(r['reference_id'])
        instance=(r['map_id'],r['round_num'],r.get('instance_id'))
        if not r.get('instance_id') or instance in instances:raise ValueError('Do not count adjacent frames as independent instances')
        instances.add(instance)
        if r.get('agent') not in AGENTS or len(r.get('center_native',[]))!=2:raise ValueError('Invalid reference identity or geometry')
        if not all(math.isfinite(v) for v in r['center_native']):raise ValueError('Nonfinite reference center')
        if r.get('source_height')!=1080:raise ValueError('Five-pixel gate requires native 1080p source')
        if len(r.get('video_window_ms',[]))!=2 or r['video_window_ms'][1]<=r['video_window_ms'][0]:raise ValueError('Invalid source interval')
        if not any(w['map_id']==r['map_id'] and w['round_num']==r['round_num'] and w['asset_id']==r['asset_id']
                   and w['video_window_ms'][0]<=r['video_window_ms'][0] and r['video_window_ms'][1]<=w['video_window_ms'][1] for w in windows):
            raise ValueError('Reference lies outside enumerated source windows')
    splits=read(root/'splits.json',{'maps':{}})['maps']
    for w in windows:
        info=splits.get(w['map_id'])
        if not info or info['split']!='test' or info['asset_id']!=w['asset_id']:raise ValueError('Reference window is not a frozen held-out source')
    value={'version':VERSION,'reference':reference,'reference_sha256':store.digest(reference),
           'splits_sha256':store.digest(splits)}
    path=root/'test-reference-freeze.json'
    if path.exists() and read(path)!=value:raise ValueError('Final-test reference is already frozen')
    store.atomic_json(path,value)
    return value


def evaluate(reference,predictions):
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    refs=reference['instances'];windows=reference['windows']
    ids=set()
    for p in predictions:
        if not p.get('id') or p['id'] in ids:raise ValueError('Unique observed prediction IDs required')
        ids.add(p['id'])
        if len(p.get('center_native',[]))!=2 or not all(math.isfinite(v) for v in p['center_native']):
            raise ValueError('Predictions require finite native-pixel centers')
        if len(p.get('video_window_ms',[]))!=2 or not all(math.isfinite(v) for v in p['video_window_ms']) or p['video_window_ms'][0]>p['video_window_ms'][1]:
            raise ValueError('Predictions require ordered source intervals')
        if p.get('cast_id') and p.get('agent') not in AGENTS:raise ValueError('Assigned predictions require a known agent')
    # Only evaluate predictions observed inside predeclared source windows.
    pred=[p for p in predictions if any(p['map_id']==w['map_id'] and p['round_num']==w['round_num'] and p['asset_id']==w['asset_id']
          and max(p['video_window_ms'][0],w['video_window_ms'][0])<=min(p['video_window_ms'][1],w['video_window_ms'][1]) for w in windows)]
    costs=np.full((len(refs),len(pred)),1e6);distances={}
    for i,r in enumerate(refs):
        for j,p in enumerate(pred):
            if (r['map_id'],r['round_num'],r['asset_id'])!=(p['map_id'],p['round_num'],p['asset_id']):continue
            if max(r['video_window_ms'][0],p['video_window_ms'][0])>min(r['video_window_ms'][1],p['video_window_ms'][1]):continue
            d=math.dist(r['center_native'],p['center_native'])
            # Match within a fixed broad radius for error measurement. Recall
            # requires <=5 px, so the broad matching gate cannot hide poor centers.
            if d<=20:costs[i,j]=d;distances[i,j]=d
    ii,jj=linear_sum_assignment(costs);matched={int(i):int(j) for i,j in zip(ii,jj) if costs[i,j]<1e6}
    output={};used=set(matched.values())
    for agent in AGENTS:
        indices=[i for i,r in enumerate(refs) if r['agent']==agent]
        hits=[i for i in indices if i in matched and distances[i,matched[i]]<=5]
        errors=[distances[i,matched[i]] for i in indices if i in matched]
        resolved=[i for i in indices if refs[i].get('cast_id') is not None]
        assigned=[i for i in resolved if i in matched and pred[matched[i]].get('cast_id') is not None]
        correct=[i for i in assigned if pred[matched[i]]['cast_id']==refs[i]['cast_id'] and pred[matched[i]].get('agent')==agent]
        false=[p for j,p in enumerate(pred) if j not in used and p.get('agent')==agent and p.get('cast_id')]
        n=len(indices);series={refs[i]['map_id'].split('-')[0] for i in indices}
        precision=len(correct)/(len(assigned)+len(false)) if assigned or false else None
        coverage=len(assigned)/len(resolved) if resolved else None
        p95=float(np.percentile(errors,95)) if errors else None
        recall=len(hits)/n if n else None
        output[agent]={'references':n,'series':len(series),'center_recall':recall,'center_error_p95_px':p95,
                       'exact_cast_references':len(resolved),'assigned_casts':len(assigned),'correct_casts':len(correct),
                       'false_assigned_instances':len(false),'cast_precision':precision,'cast_coverage':coverage,
                       'passed':n>=30 and len(series)>=2 and recall is not None and recall>=.9
                                and p95 is not None and p95<=5 and precision is not None and precision>=.95
                                and coverage is not None and coverage>=.8}
    covered={tag for r in refs for tag in r.get('scenarios',[])}
    missing=sorted(SCENARIOS-covered)
    return {'version':VERSION,'agents':output,'unmatched_predictions':len(pred)-len(used),
            'missing_scenarios':missing,'passed':all(r['passed'] for r in output.values()) and not missing}


def run(prediction_file,model_file,root=ROOT):
    frozen=read(root/'test-reference-freeze.json');model=read(model_file);document=read(prediction_file)
    if not frozen or frozen['reference_sha256']!=store.digest(frozen['reference']):raise ValueError('Frozen source reference required')
    if frozen['splits_sha256']!=store.digest(read(root/'splits.json')['maps']):raise ValueError('Source splits changed after reference freeze')
    if sha256(Path(model['weights']))!=model['model_sha256'] or document.get('model_sha256')!=model['model_sha256']:raise ValueError('Predictions must match candidate model weights')
    result=evaluate(frozen['reference'],document['predictions'])
    result.update(model_sha256=model['model_sha256'],reference_sha256=frozen['reference_sha256'],
                  predictions_sha256=store.digest(document),pilot=model.get('pilot',True))
    result['passed']=result['passed'] and not result['pilot']
    store.atomic_json(root/'acceptance.json',result)
    return result


def promote(prediction_file, model_file, root=ROOT):
    # Recompute rather than trusting an editable "passed" flag in an old report.
    result=run(prediction_file,model_file,root)
    if not result['passed']:raise ValueError('All eight agents and required scenarios must pass; candidate remains inactive')
    model=read(model_file)
    from .smoke_registry import CLASSES
    if model.get('classes')!=list(CLASSES):raise ValueError('Unexpected model classes')
    value=model|{'acceptance':'accepted','acceptance_sha256':store.digest(result)}
    store.atomic_json(root/'active-model.json',value)
    return {'status':'promoted','model_sha256':model['model_sha256']}


def export_predictions(maps, output, model_file, source_root=store.ROOT):
    """Read cached observations only. No video decoding or model execution."""
    from .smoke_yolo import model_metadata
    from .smoke_locations import derive
    from .attribution_features import inverse_points
    from .replay import context
    model=model_metadata(model_file);predictions=[]
    for mid in maps:
        cfg=read(source_root/'configs'/f'{mid}.json')
        for rnd in cfg['rounds']:
            payload,_=store.load(mid,rnd['round_num'],source_root)
            stage=(payload or {}).get('coverage',{}).get('yolo_smoke',{})
            if stage.get('status')!='available' or stage.get('model_sha256')!=model['model_sha256']:
                raise ValueError(f'{mid} round {rnd["round_num"]}: missing current candidate observations')
            rows,_=derive(payload|context(mid,rnd['round_num']))
            raw={p['id']:p for p in payload.get('smoke_positions',[])}
            if any(raw[r['id']]['quality']['method']=='manual' for r in rows['rows']):
                raise ValueError('Model acceptance cannot include manually corrected predictions')
            for r in rows['rows']:
                predictions.append({'id':r['id'],'map_id':mid,'round_num':rnd['round_num'],
                    'asset_id':cfg['video']['asset_id'],'agent':r['agent'],'cast_id':r['cast_id'],
                    'center_native':list(inverse_points([r['center_plot_percent']],cfg['minimap'])[0]),
                    'video_window_ms':r['source_video_window_ms']})
    document={'model_sha256':model['model_sha256'],'predictions':predictions}
    store.atomic_json(output,document)
    return {'predictions':len(predictions),'output':str(output)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze');f.add_argument('reference',type=Path)
    e=sub.add_parser('evaluate');e.add_argument('predictions',type=Path);e.add_argument('--model',type=Path,default=ROOT/'candidate-model.json')
    pr=sub.add_parser('promote');pr.add_argument('predictions',type=Path);pr.add_argument('--model',type=Path,default=ROOT/'candidate-model.json')
    ex=sub.add_parser('export');ex.add_argument('--maps',nargs='+',required=True);ex.add_argument('--output',type=Path,required=True);ex.add_argument('--model',type=Path,default=ROOT/'candidate-model.json')
    a=p.parse_args()
    if a.command=='freeze':value=freeze_reference(a.reference,a.root)
    elif a.command=='export':value=export_predictions(a.maps,a.output,a.model)
    elif a.command=='promote':value=promote(a.predictions,a.model,a.root)
    else:value=run(a.predictions,a.model,a.root)
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
