"""Freeze suggestion candidates, then compare with corrected development labels."""
import argparse
from pathlib import Path
import cv2
from .recognition_review import read,sha
from .recognition_suggestions import build_sova_bank,check_hint,propose_boundary
from .recognition_crops import agent_crop
from . import store


def run(root,output):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new output directory')
    rows=[r for name in ('samples-004','samples-005') for r in read(root/name/'samples.json')['samples']]
    bank=build_sova_bank(rows);output.mkdir(parents=True)
    store.atomic_json(output/'sova-prototypes.json',bank)
    batch=root/'review-003';original=read(batch/'review-manifest.json')
    suggestions=read(batch/'preannotations.json')['samples'];predictions=[]
    for row in original['samples']:
        cached=suggestions[row['sample_id']]
        if row['task']=='agent':
            values=cached['values'];image_path=batch/row['context_path']
            if sha(image_path)!=row['files'][row['context_path']]:raise ValueError('Frame drift')
            crop=agent_crop(cv2.imread(str(image_path)),values['center_px'],values['diameter_px'])
            predictions.append(dict(sample_id=row['sample_id'],task='agent',
                old_hint=values.get('agent'),appearance=check_hint(crop['texture_rgb'],values.get('agent'),bank)))
        else:
            predictions.append(dict(sample_id=row['sample_id'],task='hud_life',
                boundary=propose_boundary(cached['timeline'])))
    store.atomic_json(output/'predictions.json',dict(samples=predictions,
        source_manifest_sha256=sha(batch/'review-manifest.json'),
        cached_suggestions_sha256=sha(batch/'preannotations.json'),bank_sha256=sha(output/'sova-prototypes.json')))
    # Only now open the corrected target labels.
    refs={r['sample_id']:r for r in read(root/'import-005/human-manifest.json')['samples']}
    avatar=[];boundaries=[]
    for p in predictions:
        ref=refs[p['sample_id']]
        if p['task']=='agent':
            avatar.append(dict(sample_id=p['sample_id'],expected=ref['agent'],
                old_hint=p['old_hint'],**p['appearance']))
        elif ref.get('first_dead_ms') is not None and p['boundary']:
            b=p['boundary'];truth=ref['first_dead_ms']
            boundaries.append(dict(sample_id=p['sample_id'],human_first_dead_ms=truth,**b,
                old_absolute_error_ms=abs(b['first_clear_dead_ms']-truth),
                new_candidate_absolute_error_ms=abs(b['transition_candidate_ms']-truth)))
    report=dict(purpose='development_suggestion_optimization',independent_acceptance=False,
        predictions_sha256=sha(output/'predictions.json'),avatar_findings=avatar,boundary_findings=boundaries,
        avatars=dict(total=len(avatar),accepted=sum(r['accepted'] for r in avatar),
            accepted_wrong=sum(r['accepted'] and r['agent']!=r['expected'] for r in avatar),
            abstained=sum(not r['accepted'] for r in avatar)),
        boundaries=dict(total=len(boundaries),
            old_mean_absolute_error_ms=sum(r['old_absolute_error_ms'] for r in boundaries)/len(boundaries),
            new_candidate_mean_absolute_error_ms=sum(r['new_candidate_absolute_error_ms'] for r in boundaries)/len(boundaries),
            old_exact=sum(r['old_absolute_error_ms']<1e-3 for r in boundaries),
            new_candidate_exact=sum(r['new_candidate_absolute_error_ms']<1e-3 for r in boundaries)),
        limitations=['Development choices informed by current feedback; no independent accuracy claim',
            'Visual guard supports only Sova; no nine-agent classifier or named-player inference',
            'Transition proposals may be earlier than visible death; never overwrite life-observation truth',
            '5fps cached observations only; 15fps refinement remains pending'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k not in ('avatar_findings','boundary_findings')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(p.parse_args())))
