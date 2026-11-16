"""Second experiment: earlier exposed holdout is development, never validation."""
from __future__ import annotations
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
from . import store
from .omen_instances import read_current
from .omen_detector_acceptance import score_frame, summary
from .omen_ring_shape import accepted, features, VERSION

ROOT = store.ROOT / 'validation/omen-detector-shape-v2'
PREVIOUS = store.ROOT / 'validation/omen-detector-low-saturation'
GRID = [dict(min_ring_fraction=f, min_hollow_contrast=c)
        for f,c in itertools.product((.6,.7,.8),(30,45,60))]


def code_hashes():
    return {n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ('omen_flight.py','omen_ring_shape.py','omen_shape_benchmark.py')}


def filtered(rows, labels, metrics, config):
    out=[]
    for row,label in zip(rows,labels):
        keep=[]
        for h in row['detections']:
            feature=metrics.get((row['cast_id'],row['frame_index'],h['x'],h['y']))
            if h.get('detector_branch') == 'original' or accepted(feature,**config):
                keep.append({k:v for k,v in h.items() if k not in ('evaluation','error_kind','truth_index')})
        detections,matched=score_frame(keep,label)
        out.append({**row,'detections':detections,'matched_truth':matched})
    return out


def develop():
    if (ROOT/'parameter-freeze.json').exists():
        raise ValueError('Experiment already frozen; create a new version instead of retuning')
    started=time.monotonic();datasets={};allmetrics={};input_hashes={}
    for name,sourcepath,labelpath,resultpath,variant in [
        ('original_development',store.ROOT/'validation/omen-detector-recall/source-frames.json',PREVIOUS/'development-annotations.json',PREVIOUS/'development-results.json','30'),
        ('exposed_previous_holdout',PREVIOUS/'holdout/source-frames.json',PREVIOUS/'holdout/annotations.json',PREVIOUS/'holdout/results.json','selected')]:
        source,labels,result=map(read_current,(sourcepath,labelpath,resultpath))
        for p in (sourcepath,labelpath,resultpath):input_hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        flat={(case['cast_id'],f['index']):f for case in labels['rows'] for f in case['frames']}
        metrics={}
        bycast={r['cast_id']:r for r in source['rows']}
        rows=result['variants'][variant]['0.5']['rows']
        for cast_id,src in bycast.items():
            with np.load(src['native_cache']) as archive:
                for row in (r for r in rows if r['cast_id']==cast_id):
                    label=flat[cast_id,row['frame_index']];image=archive['images'][label['native_index']]
                    for h in row['detections']:
                        if h.get('detector_branch')=='low_saturation':
                            metrics[cast_id,row['frame_index'],h['x'],h['y']]=features(image,h)
        datasets[name]=(result,variant,flat,metrics);allmetrics[name]=metrics
    comparisons=[]
    for config in GRID:
        output={};reasons=[]
        for name,(result,variant,flat,metrics) in datasets.items():
            output[name]={}
            for t in ('0.5','0.61'):
                rows=result['variants'][variant][t]['rows'];labels=[flat[r['cast_id'],r['frame_index']] for r in rows]
                scored=filtered(rows,labels,metrics,config);new=summary(scored);old=result['variants']['original'][t]['summary']
                output[name][t]={'summary':new,'rows':scored}
                if name=='original_development' and t=='0.5' and new['teal']['target_hits']<39:reasons.append(name+':target_below_39')
                for colour in ('red','teal'):
                    if old[colour]['precision'] is not None and (new[colour]['precision'] is None or new[colour]['precision']+1e-12<old[colour]['precision']):reasons.append(name+':'+t+':precision:'+colour)
                if new['red']['tp']!=old['red']['tp']:reasons.append(name+':red_regression')
                if sum(new[c]['fp']-old[c]['fp'] for c in ('red','teal'))/len(rows)>.05+1e-12:reasons.append(name+':'+t+':extra_fp')
        combined=summary([r for data in output.values() for r in data['0.5']['rows']])
        comparisons.append({'config':config,'passed':not reasons,'reasons':reasons,'combined':combined,'datasets':output})
    passed=[r for r in comparisons if r['passed']]
    passed.sort(key=lambda r:(-r['combined']['teal']['precision'],-r['combined']['teal']['recall'],-r['config']['min_hollow_contrast'],-r['config']['min_ring_fraction']))
    selected=passed[0] if passed else None
    report={'version':VERSION,'input_sha256':input_hashes,'source_sha256':code_hashes(),'scope':'417 previously exposed frames; development only, including failed former holdout',
            'grid':GRID,'comparisons':comparisons,'selected':selected['config'] if selected else None,'elapsed_seconds':time.monotonic()-started}
    store.atomic_json(ROOT/'development-results.json',report)
    if selected:
        store.atomic_json(ROOT/'parameter-freeze.json',{'config':selected['config'],'code_sha256':code_hashes(),'development_digest':store.digest(report),'validation_seen':False,'production_enabled':False})
    return report


if __name__=='__main__':
    report=develop()
    print(json.dumps({'selected':report['selected'],'elapsed_seconds':report['elapsed_seconds']}))
    for row in report['comparisons']:
        print(json.dumps({'config':row['config'],'passed':row['passed'],'reasons':row['reasons'],'metrics':row['combined']}))
