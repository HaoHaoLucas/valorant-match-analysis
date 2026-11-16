"""Evaluate training-only agent templates on independent detector crops."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from . import store
from .trajectory_stage1_identity import read, digest, texture
from .trajectory_stage1_experiments import audit_samples


def feature(image):
    import numpy as np
    pixels = texture(image).astype(np.float32).reshape(-1)
    pixels -= pixels.mean()
    norm = float(np.linalg.norm(pixels))
    return pixels/norm if norm else pixels*0


def evaluate(manifest, baseline, preflight, output, classifier=None, device='cpu'):
    import cv2
    import numpy as np
    import math
    rows = read(manifest)['samples']
    audit = audit_samples(rows)
    if audit['errors']:
        raise ValueError('; '.join(audit['errors']))
    if any(r['split'] != 'train' for r in rows):
        raise ValueError('Template source must be training only')
    templates = []
    for row in rows:
        if digest(row['image_path']) != row['image_sha256']:
            raise ValueError('Template hash drift')
        if row['label'] != 'non_player':
            templates.append((row['label'], feature(cv2.imread(row['image_path']))))
    if not templates:
        raise ValueError('No human-confirmed agent templates')
    crop_classifier = None
    if classifier:
        from .trajectory_stage1_identity import CropClassifier
        crop_classifier=CropClassifier(classifier,device=device)
    pre = read(preflight)
    selection_pin = pre['provenance']['selection']
    if digest(selection_pin['path']) != selection_pin['sha256']:
        raise ValueError('Selection drift')
    selection = {r['id']:r for r in read(selection_pin['path'])['rows'] if r['kind']=='frame'}
    frozen_baseline = read(baseline)
    if frozen_baseline.get('hints_enabled') is not False:
        raise ValueError('Only independent detector predictions are allowed')
    predictions = []
    for frame in frozen_baseline['frames']:
        if frame['map_id'] != '274-m2':
            continue
        meta = selection[frame['id']]
        image_path = Path(selection_pin['path']).parent/meta['image_path']
        if digest(image_path) != meta['image_sha256']:
            raise ValueError('Development image changed')
        image = cv2.imread(str(image_path))
        detections = []
        for detection in frame['detections']:
            x1,y1,x2,y2 = detection['box']
            crop = image[max(0,math.floor(y1)):min(image.shape[0],math.ceil(y2)),
                         max(0,math.floor(x1)):min(image.shape[1],math.ceil(x2))]
            f = feature(crop)
            scores = {}
            for label, vector in templates:
                scores[label] = max(scores.get(label,-1),float(np.dot(f,vector)))
            if crop_classifier is not None:
                scores=crop_classifier.scores(crop)
            ordered = sorted(scores.items(), key=lambda pair:pair[1], reverse=True)
            detections.append(dict(box=detection['box'], agent=ordered[0][0],
                similarity=ordered[0][1], margin=ordered[0][1]-ordered[1][1], scores=scores))
        predictions.append(dict(id=frame['id'], detections=detections))
    output = Path(output)
    if output.exists():
        raise ValueError('Evaluation output must be new')
    output.mkdir(parents=True)
    store.atomic_json(output/'predictions.json', dict(version='stage1-template-predictions-1',
        method='resnet18_softmax' if classifier else 'maximum_per_agent_inner_grayscale_cosine',
        classifier_sha256=digest(Path(classifier)/'candidate.json') if classifier else None,
        templates_sha256=digest(manifest), baseline_sha256=digest(baseline), frames=predictions))
    frozen_hash = digest(output/'predictions.json')
    # References are opened only after predictions are frozen.
    reference_pin = pre['provenance']['snapshot']
    if digest(reference_pin['path']) != reference_pin['sha256']:
        raise ValueError('Reference drift')
    reference = read(reference_pin['path'])
    roster = reference['setup']['inputs']['274-m2']['roster']
    from .player_icon_circle_v2 import _match_center
    findings, total = [], 0
    rejection=dict(true_players_rejected=0,unmatched_detections_rejected=0,
                   baseline_matched_players=0,baseline_unmatched_detections=0)
    coverage = Counter()
    for frame in predictions:
        annotations = reference['reviews']['rows'][frame['id']]['annotations']
        targets = []
        for a in annotations:
            slot = a.get('player_slot')
            if a.get('center_readable') and type(slot) is int and 1 <= slot <= len(roster):
                targets.append(dict(box=a['box'], agent=roster[slot-1]['agent']))
        total += len(targets)
        coverage.update(t['agent'] for t in targets)
        matches = _match_center(frame['detections'], targets)['matches']
        matched_indices={m['prediction_index'] for m in matches}
        for index,detection in enumerate(frame['detections']):
            is_player=index in matched_indices
            rejection['baseline_matched_players' if is_player else 'baseline_unmatched_detections']+=1
            if detection['agent']=='non_player':
                rejection['true_players_rejected' if is_player else 'unmatched_detections_rejected']+=1
        for match in matches:
            prediction = frame['detections'][match['prediction_index']]
            target = targets[match['target_index']]
            findings.append(dict(frame_id=frame['id'], **prediction, expected_agent=target['agent'],
                correct=prediction['agent']==target['agent']))
    curves = []
    for threshold in (0,.2,.3,.4,.5,.6,.7,.8,.9):
        for margin in (0,.05,.1,.2):
            accepted = [f for f in findings if f['agent']!='non_player' and f['similarity'] >= threshold and f['margin'] >= margin]
            correct = sum(f['correct'] for f in accepted)
            curves.append(dict(threshold=threshold, margin=margin, assigned=len(accepted),
                correct=correct, error_rate=1-correct/len(accepted) if accepted else None,
                accuracy=correct/len(accepted) if accepted else None,
                coverage=len(accepted)/total if total else None))
    result = dict(version='stage1-template-evaluation-1', predictions_sha256=frozen_hash,
        evaluation_sha256=reference_pin['sha256'], training_samples=len(rows),
        template_agents=sorted({r['label'] for r in rows}),
        development_target_agents=dict(coverage), target_count=total,
        matched_count=len(findings), curves=curves, findings=findings,
        rejection_ablation=rejection,
        rejection_default_enabled=False,
        limitations=['No non_player rejection; all detector crops retained',
                    'Agent recognition only; team and player identity not evaluated',
                    'No separate human visual-readability labels in development',
                    'Development working points cannot establish held-out accuracy'])
    store.atomic_json(output/'evaluation.json', result)
    return result


def main(argv=None):
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','baseline','preflight','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--classifier',type=Path)
    p.add_argument('--device',default='cpu')
    result=evaluate(**vars(p.parse_args(argv)))
    print(json.dumps({k:v for k,v in result.items() if k!='findings'},indent=2))


if __name__ == '__main__':
    main()
