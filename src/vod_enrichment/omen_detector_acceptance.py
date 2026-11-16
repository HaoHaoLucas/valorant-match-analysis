"""Frozen detector comparisons. Never writes replay, tracking or default results."""
from __future__ import annotations

import hashlib
import importlib.util
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import store
from .omen_instances import read_current
from .omen_detector_recall import BENCH

ROOT = store.ROOT / 'validation/omen-detector-low-saturation'
CORE = ('x', 'y', 'colour', 'score', 'halo_contrast')


def baseline_module(root=ROOT):
    manifest = read_current(BENCH/'manifest.json')
    for name, sha in manifest['source_code_sha256'].items():
        assert hashlib.sha256((root/'baseline'/name).read_bytes()).hexdigest() == sha, name
    # Shared mask must not drift under a supposedly frozen baseline.
    assert hashlib.sha256(Path(__file__).with_name('attribution_features.py').read_bytes()).hexdigest() == manifest['source_code_sha256']['attribution_features.py']
    spec = importlib.util.spec_from_file_location('src.vod_enrichment._frozen_ring_detector', root/'baseline/omen_flight.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inside(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def score_frame(found, label):
    """Maximum-cardinality one-to-one matching before unknown-area exclusion."""
    truth = label['positives']
    costs = np.full((len(truth), len(found)+len(truth)), 1000., dtype=float)
    for i, gt in enumerate(truth):
        for j, hit in enumerate(found):
            distance = math.dist(gt['center_native_px'], [hit['x'], hit['y']])
            if gt['colour'] == hit['colour'] and distance <= 5:
                costs[i,j] = distance
    matched = {}
    if len(truth):
        a, b = linear_sum_assignment(costs)
        matched = {int(j):int(i) for i,j in zip(a,b) if j < len(found) and costs[i,j] <= 5}
    rows=[]
    for j, hit in enumerate(found):
        point=[hit['x'],hit['y']]
        near_truth=any(g['colour']==hit['colour'] and math.dist(g['center_native_px'],point)<=5 for g in truth)
        if j in matched:
            state='tp';kind=None
        elif not near_truth and any(inside(point, box) for box in label['ignore_boxes']):
            state='ignored';kind='unreadable_or_ambiguous'
        else:
            state='fp';kind=next((r['kind'] for r in label['negative_regions'] if inside(point,r['box'])), 'map_line_or_other_background')
        rows.append({**hit,'evaluation':state,'error_kind':kind,'truth_index':matched.get(j)})
    return rows, sorted(matched.values())


def summary(rows):
    out={}
    for colour in ('red','teal'):
        hits=[h for r in rows for h in r['detections'] if h['colour']==colour]
        counts=Counter(h['evaluation'] for h in hits)
        visible=sum(g['colour']==colour for r in rows for g in r['positives'])
        target_visible=sum(g['colour']==colour and g.get('target_regression') for r in rows for g in r['positives'])
        target_hits=sum(g['colour']==colour and g.get('target_regression') for r in rows for i,g in enumerate(r['positives']) if i in r['matched_truth'])
        tp,fp=counts['tp'],counts['fp']
        out[colour]={'visible':visible,'tp':tp,'fp':fp,'ignored':counts['ignored'],
                     'recall':tp/visible if visible else None,'precision':tp/(tp+fp) if tp+fp else None,
                     'fp_per_frame':fp/len(rows) if rows else None,'target_visible':target_visible,'target_hits':target_hits,
                     'false_positive_categories':dict(Counter(h['error_kind'] for h in hits if h['evaluation']=='fp'))}
    return out


def select_parameter(variants, frames):
    base=variants['original']['0.5']['summary']
    decisions=[]
    for s in (30,40,50):
        metrics=variants[str(s)]['0.5']['summary']; reasons=[]
        if metrics['teal']['target_hits'] < 39: reasons.append('teal_target_hits_below_39_of_77')
        if not variants[str(s)]['red_original_candidates_retained']: reasons.append('red_regression')
        for threshold in ('0.5','0.61'):
            m=variants[str(s)][threshold]['summary'];b=variants['original'][threshold]['summary']
            for colour in ('red','teal'):
                if b[colour]['precision'] is not None and (m[colour]['precision'] is None or m[colour]['precision']+1e-12 < b[colour]['precision']):
                    reasons.append(f'{colour}_precision_regression_at_{threshold}')
            if (sum(m[c]['fp'] for c in m)-sum(b[c]['fp'] for c in b))/frames > .05+1e-12:
                reasons.append(f'additional_false_positives_exceed_0.05_per_frame_at_{threshold}')
        decisions.append({'saturation_min':s,'passed':not reasons,'reasons':reasons,
                          'teal_precision':metrics['teal']['precision'],'teal_recall':metrics['teal']['recall']})
    passed=[d for d in decisions if d['passed']]
    passed.sort(key=lambda d:(-(d['teal_precision'] or 0),-(d['teal_recall'] or 0),-d['saturation_min']))
    return {'selected_saturation_min':passed[0]['saturation_min'] if passed else None,'decisions':decisions}


def compare_development(root=ROOT):
    from .omen_flight import candidates, DETECTOR_VERSION
    if (root/'holdout/results.json').exists():
        raise ValueError('Development comparison is frozen after holdout exposure; use a new experiment directory')
    start=time.monotonic()
    source=read_current(BENCH/'source-frames.json');labels=read_current(root/'development-annotations.json')
    freeze=read_current(root/'development-freeze.json')
    assert store.digest(source)==labels['source_digest']==freeze['source_digest']
    assert store.digest(labels)==freeze['annotations_digest']
    assert labels['original_annotations_digest']==store.digest(read_current(BENCH/'annotations.json'))
    frozen=baseline_module(root);template=frozen.load_template()
    oldresults=read_current(BENCH/'results.json')
    variants={key:{'0.5':{'rows':[]},'0.61':{'rows':[]},'red_original_candidates_retained':True} for key in ('original','30','40','50')}
    native_digests={}
    for case,src,old in zip(labels['rows'],source['rows'],oldresults['rows']):
        assert case['cast_id']==src['cast_id']==old['cast_id']
        cache=Path(src['native_cache'])
        native_digests[str(cache)]=hashlib.sha256(cache.read_bytes()).hexdigest()
        with np.load(cache) as archive:
            images=archive['images']
            for label,oldframe in zip(case['frames'],old['frames']):
                assert label['index']==oldframe['index']
                image=images[label['native_index']]
                for t in (.50,.61):
                    original=frozen.candidates(image,template,t)
                    current_original=candidates(image,template,t,teal_saturation_min=None)
                    assert [{k:h[k] for k in CORE} for h in original]==[{k:h[k] for k in CORE} for h in current_original]
                    # Original target recall must reproduce frozen detector output.
                    point=oldframe['center_native_px']
                    if point is not None:
                        actual=any(h['colour']==case['colour'] and math.dist([h['x'],h['y']],point)<=5 for h in original)
                        assert actual==oldframe['detected_050' if t==.50 else 'detected_061']
                    for key in variants:
                        found=original if key=='original' else candidates(image,template,t,teal_saturation_min=int(key))
                        if key != 'original':
                            assert [h for h in found if h['colour']=='red']==[h for h in current_original if h['colour']=='red']
                        scored,matched=score_frame(found,label)
                        variants[key][str(t)]['rows'].append({'cast_id':case['cast_id'],'map_id':case['map_id'],
                            'frame_index':label['index'],'video_ms':label['video_ms'],'positives':label['positives'],
                            'detections':scored,'matched_truth':matched})
    for v in variants.values():
        for t in ('0.5','0.61'):
            v[t]['summary']=summary(v[t]['rows'])
            v[t]['by_map']={m:summary([r for r in v[t]['rows'] if r['map_id']==m]) for m in ('270-m1','274-m1','274-m2')}
    selection=select_parameter(variants,300)
    result={'detector_version':DETECTOR_VERSION,'source_digest':store.digest(source),'annotations_digest':store.digest(labels),
        'baseline_source_sha256':read_current(BENCH/'manifest.json')['source_code_sha256'],
        'candidate_source_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('omen_flight.py','omen_detector_acceptance.py','omen_detector_recall.py')},
        'native_cache_sha256':native_digests,'frames':300,'original_target_regression_reproduced':True,
        'scope':labels['scope'],'second_human_review':False,'variants':variants,'selection':selection,
        'elapsed_seconds':round(time.monotonic()-start,3),'tracking_called':False}
    store.atomic_json(root/'development-results.json',result)
    # Acceptance belongs to this exact code/annotation combination.
    store.atomic_json(root/'selection.json',{'development_results_digest':store.digest(result),**selection,
        'holdout_status':'not_run' if selection['selected_saturation_min'] else 'not_run_development_gate_failed',
        'default_enabled':False})
    failures=[{'saturation_min':d['saturation_min'],'stage':'development','reasons':d['reasons']} for d in selection['decisions'] if not d['passed']]
    store.atomic_json(root/'failure-ledger.json',{'rows':failures,'four_map_processing':'pending_detector_acceptance','default_promoted':False})
    return result
