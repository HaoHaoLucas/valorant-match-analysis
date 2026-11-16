"""One frozen validation of the development-selected Omen detector."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import store
from .omen_instances import read_current
from .omen_detector_acceptance import ROOT, CORE, baseline_module, score_frame, summary


def evaluate(root=ROOT):
    from .omen_flight import candidates
    bench=root/'holdout'
    if (bench/'results.json').exists():
        raise ValueError('Holdout already evaluated; preserve it and use a new untouched set for another iteration')
    source=read_current(bench/'source-frames.json');labels=read_current(bench/'annotations.json')
    freeze=read_current(bench/'annotations-freeze.json');parameters=read_current(bench/'parameter-freeze.json')
    assert store.digest(labels)==freeze['annotations_digest']
    assert store.digest(source)==labels['source_digest']==freeze['source_digest']
    assert store.digest(parameters)==labels['parameter_freeze_digest']==freeze['parameter_freeze_digest']
    assert hashlib.sha256(Path(__file__).with_name('omen_flight.py').read_bytes()).hexdigest()==parameters['detector_sha256']
    assert store.digest(read_current(root/'selection.json'))==parameters['selection_digest']
    s=parameters['saturation_min'];assert s in (30,40,50)
    baseline=baseline_module(root);template=baseline.load_template();started=time.monotonic()
    variants={k:{str(t):{'rows':[]} for t in (.50,.61)} for k in ('original','selected')}
    caches={};skipped=[]
    for case,src in zip(labels['rows'],source['rows']):
        assert case['cast_id']==src['cast_id']
        path=Path(src['native_cache']);caches[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as archive:
            images=archive['images']
            for f in case['frames']:
                if not f.get('live',True):
                    skipped.append({'cast_id':case['cast_id'],'frame_index':f['index'],'reason':'non_live_no_minimap'});continue
                image=images[f['native_index']]
                for t in (.50,.61):
                    original=baseline.candidates(image,template,t)
                    selected=candidates(image,template,t,teal_saturation_min=s)
                    assert [{k:h[k] for k in CORE} for h in original if h['colour']=='red']==[{k:h[k] for k in CORE} for h in selected if h['colour']=='red']
                    for key,hits in [('original',original),('selected',selected)]:
                        detections,matched=score_frame(hits,f)
                        variants[key][str(t)]['rows'].append({'cast_id':case['cast_id'],'map_id':case['map_id'],
                            'frame_index':f['index'],'video_ms':f['video_ms'],'positives':f['positives'],
                            'detections':detections,'matched_truth':matched})
    n=len(variants['original']['0.5']['rows']);reasons=[]
    for v in variants.values():
        for t in ('0.5','0.61'):
            v[t]['summary']=summary(v[t]['rows'])
            v[t]['by_map']={m:summary([r for r in v[t]['rows'] if r['map_id']==m]) for m in ('270-m1','274-m1','274-m2')}
    for t in ('0.5','0.61'):
        old=variants['original'][t]['summary'];new=variants['selected'][t]['summary']
        if t=='0.5' and (new['teal']['recall'] is None or new['teal']['recall']<=old['teal']['recall']):reasons.append('teal_recall_not_improved')
        for colour in ('red','teal'):
            if old[colour]['precision'] is not None and (new[colour]['precision'] is None or new[colour]['precision']+1e-12<old[colour]['precision']):reasons.append(colour+'_precision_regression_at_'+t)
        if new['red']['tp']<old['red']['tp']:reasons.append('red_recall_regression_at_'+t)
        if (sum(new[c]['fp'] for c in new)-sum(old[c]['fp'] for c in old))/n>.05+1e-12:reasons.append('additional_false_positives_exceed_0.05_per_frame_at_'+t)
    report={'saturation_min':s,'frames':n,'sampled_frames':120,'skipped':skipped,'annotations_digest':store.digest(labels),
            'parameters_digest':store.digest(parameters),'detector_sha256':parameters['detector_sha256'],
            'native_cache_sha256':caches,'source_digest':store.digest(source),'second_human_review':False,
            'scope':labels['scope'],'variants':variants,'passed':not reasons,'reasons':reasons,
            'elapsed_seconds':round(time.monotonic()-started,3),'evaluations':1}
    store.atomic_json(bench/'results.json',report)
    selection=read_current(root/'selection.json')
    selection.update(holdout_status='passed' if report['passed'] else 'failed',holdout_results_digest=store.digest(report))
    store.atomic_json(root/'selection.json',selection)
    ledger=read_current(root/'failure-ledger.json')
    ledger['four_map_processing']='authorized_detector_passed' if report['passed'] else 'not_run_holdout_gate_failed'
    if reasons:ledger['rows'].append({'saturation_min':s,'stage':'holdout','reasons':reasons})
    store.atomic_json(root/'failure-ledger.json',ledger)
    return report


if __name__=='__main__':
    r=evaluate()
    print(json.dumps({k:r[k] for k in ('passed','reasons','frames')}))
    print(json.dumps({k:v['0.5']['summary'] for k,v in r['variants'].items()}))
