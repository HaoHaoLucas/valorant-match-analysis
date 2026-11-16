"""One-time validation of frozen hollow-ring settings on new event windows."""
import json
import time
from pathlib import Path
import numpy as np
from . import store
from .omen_instances import read_current
from .omen_shape_benchmark import ROOT, code_hashes
from .omen_detector_acceptance import CORE, score_frame, summary, baseline_module
from . import omen_ring_shape, omen_flight


def evaluate():
    folder=ROOT/'validation'
    if (folder/'results.json').exists():raise ValueError('Validation already evaluated; do not retune on this set')
    source=read_current(folder/'source-frames.json');labels=read_current(folder/'annotations.json')
    freeze=read_current(folder/'annotations-freeze.json');params=read_current(ROOT/'parameter-freeze.json');impl=read_current(ROOT/'implementation-freeze.json')
    assert store.digest(source)==freeze['source_digest']==labels['source_digest']
    assert store.digest(labels)==freeze['annotations_digest']
    assert store.digest(impl)==freeze['implementation_digest']
    assert store.digest(params)==impl['parameter_freeze_digest']==labels['parameter_freeze_digest']
    assert code_hashes()==impl['code_sha256']
    baseline=baseline_module();template=baseline.load_template();started=time.monotonic()
    variants={v:{str(t):{'rows':[]} for t in (.5,.61)} for v in ('original','low_saturation','shape')}
    assert len(source['rows'])==len(labels['rows'])==12
    for case,src in zip(labels['rows'],source['rows']):
        assert case['cast_id']==src['cast_id']
        with np.load(src['native_cache']) as archive:
            images=archive['images']
            for label in case['frames']:
                if not label.get('live',True):continue
                image=images[label['native_index']]
                for t in (.5,.61):
                    old=baseline.candidates(image,template,t)
                    raw=omen_flight.candidates(image,template,t,teal_saturation_min=30)
                    new=omen_ring_shape.candidates(image,template,t,**params['config'])
                    assert [{k:h[k] for k in CORE} for h in new if h['colour']=='red']==[{k:h[k] for k in CORE} for h in old if h['colour']=='red']
                    for v,hits in [('original',old),('low_saturation',raw),('shape',new)]:
                        detections,matched=score_frame(hits,label)
                        variants[v][str(t)]['rows'].append({'cast_id':case['cast_id'],'map_id':case['map_id'],'frame_index':label['index'],'video_ms':label['video_ms'],'positives':label['positives'],'detections':detections,'matched_truth':matched})
    reasons=[]
    for v in variants.values():
        for t in ('0.5','0.61'):
            v[t]['summary']=summary(v[t]['rows'])
            v[t]['by_map']={m:summary([r for r in v[t]['rows'] if r['map_id']==m]) for m in ('270-m1','274-m1','274-m2')}
    n=len(variants['original']['0.5']['rows'])
    for t in ('0.5','0.61'):
        old=variants['original'][t]['summary'];new=variants['shape'][t]['summary']
        if t=='0.5' and new['teal']['tp']<=old['teal']['tp']:reasons.append('teal_recall_not_improved')
        for c in ('red','teal'):
            if old[c]['precision'] is not None and (new[c]['precision'] is None or new[c]['precision']+1e-12<old[c]['precision']):reasons.append(t+':precision_regression:'+c)
        if new['red']['tp']!=old['red']['tp']:reasons.append(t+':red_regression')
        if sum(new[c]['fp']-old[c]['fp'] for c in ('red','teal'))/n>.05+1e-12:reasons.append(t+':extra_fp_exceeds_0.05')
    result={'version':omen_ring_shape.VERSION,'config':params['config'],'evaluations':1,'frames':n,'passed':not reasons,'reasons':reasons,'scope':labels['scope'],
        'source_sha256':code_hashes(),'annotations_digest':store.digest(labels),'variants':variants,'elapsed_seconds':time.monotonic()-started,'production_enabled':False}
    store.atomic_json(folder/'results.json',result)
    return result


if __name__=='__main__':
    result=evaluate()
    print(json.dumps({k:result[k] for k in ('passed','reasons','frames','elapsed_seconds')}))
    for v in result['variants']:print(v,json.dumps(result['variants'][v]['0.5']['summary']))
