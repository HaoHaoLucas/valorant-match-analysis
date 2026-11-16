"""Existing grayscale template and ring baselines on the reconciled inventory."""
import argparse
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from .recognition_review import read,sha
from .trajectory_stage1_templates import feature
from .recognition_data import AGENTS
from . import store


def ring_label(sectors):
    pixels=[p for s in sectors for p in s['hsv_pixels']]
    red=sum(p[0]<=10 or p[0]>=170 for p in pixels)
    teal=sum(70<=p[0]<=110 for p in pixels)
    if red>=6 and red>=2*max(1,teal) and red>=.2*len(pixels):return 'red'
    if teal>=6 and teal>=2*max(1,red) and teal>=.2*len(pixels):return 'teal'
    return None


def run(inventory,output):
    inventory,output=Path(inventory),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    rows=read(inventory)['samples'];avatars=[r for r in rows if r['task']=='agent']
    vectors={}
    for r in avatars:
        if sha(r['image_path'])!=r['image_sha256']:raise ValueError('Crop drift')
        vectors[r['sample_id']]=feature(cv2.imread(r['image_path']))
    templates=[r for r in avatars if r['split']=='train' and r['is_player'] and r['agent_readable'] and r['agent'] in AGENTS]
    predictions=[]
    for r in avatars:
        # Exclude the complete event block, not just this crop. No sole-candidate acceptance.
        allowed=[t for t in templates if (t['map_id'],t['event_block'])!=(r['map_id'],r['event_block'])]
        scores={}
        for t in allowed:
            score=float(vectors[t['sample_id']]@vectors[r['sample_id']])
            scores[t['agent']]=max(scores.get(t['agent'],-1),score)
        rank=sorted(scores.items(),key=lambda p:p[1],reverse=True)
        original=r['original_record'];sectors=original.get('ring_sectors')
        predictions.append(dict(sample_id=r['sample_id'],raw_top_agent=rank[0][0] if rank else None,
            raw_score=rank[0][1] if rank else None,scores=scores,accepted_identity=None,
            colour=ring_label(sectors) if sectors else None,ring_input_available=sectors is not None))
    output.mkdir(parents=True);store.atomic_json(output/'predictions.json',dict(samples=predictions,
        inventory_sha256=sha(inventory),method='existing inner grayscale cosine; leave-event-block-out',
        calibrated_acceptance=False))
    by_id={r['sample_id']:r for r in avatars};confusion=Counter();unsupported=Counter();colour=Counter();findings=[]
    for p in predictions:
        r=by_id[p['sample_id']]
        if r['is_player'] and r['agent_readable'] and r['agent'] in AGENTS:
            if r['agent'] not in p['scores']:
                unsupported[r['agent']]+=1
                findings.append(dict(sample_id=r['sample_id'],stage='agent_training_support',reason='no_clear_template_from_other_event_block',expected=r['agent']))
            else:
                confusion[f'{r["agent"]}->{p["raw_top_agent"]}']+=1
                if r['agent']!=p['raw_top_agent']:findings.append(dict(sample_id=r['sample_id'],stage='raw_agent_template_confusion',expected=r['agent'],predicted=p['raw_top_agent']))
        if r['colour_readable'] is True and r['colour'] in ('red','teal') and p['ring_input_available']:
            colour[f'{r["colour"]}->{p["colour"] or "unknown"}']+=1
            if p['colour']!=r['colour']:findings.append(dict(sample_id=r['sample_id'],stage='ring_colour',expected=r['colour'],predicted=p['colour']))
    report=dict(purpose='train_development_diagnostics',independent_acceptance=False,
        predictions_sha256=sha(output/'predictions.json'),avatar_crops=len(avatars),
        supported_class_raw_confusion=dict(confusion),no_other_event_class_support=dict(unsupported),
        ring_colour_reference_confusion=dict(colour),findings=findings,
        final_named_identity_accuracy=None,colour_to_team_accuracy=None,
        limitations=['No acceptance threshold calibrated; raw top-1 is not assigned identity',
            'Current normalized crops use human reference centers; detector-crop identity accuracy is unmeasured',
            'Colour rule is provisional and partly evaluated on prediction-exposed labels',
            'Historical colour labels absent; no independently labeled colour-to-team intervals',
            'Seven historical classes have only one event block; grouped validation removes their class support'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k!='findings'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    print(run(**vars(p.parse_args())))
