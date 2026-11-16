"""Freeze avatar detections before measuring human-reference crop loss."""
import argparse
from collections import Counter
from pathlib import Path
import math
import cv2
import numpy as np
from .recognition_review import read, sha
from .recognition_crops import agent_crop
from . import store


def run(root, candidate, output):
    from .trajectory_stage1_video import _load_detector, _detect
    from .player_icon_circle_v2 import _match_center, POLICY
    root, output = Path(root), Path(output)
    current = read(root/'CURRENT.json')
    if output.exists():
        raise ValueError('Use a new output directory')
    model = _load_detector(read(candidate))
    output.mkdir(parents=True)
    predictions = []
    for batch in current['authoritative_imports']:
        for row in read(root/batch/'review-manifest.json')['samples']:
            if row['task'] != 'agent':
                continue
            frame_path = root/batch/row['context_path']
            frame = cv2.imread(str(frame_path))
            x,y,w,h = row['minimap_box']
            boxes = _detect(model, frame[y:y+h,x:x+w], 0)
            for box in boxes:
                a,b,c,d = box['box']; box['box'] = [a+x,b+y,c+x,d+y]
            predictions.append(dict(sample_id=row['sample_id'], batch=batch,
                source_sha256=sha(frame_path), detections=boxes))
    store.atomic_json(output/'predictions.json', dict(candidate_sha256=sha(candidate),
        model_sha256=read(candidate)['model_sha256'], policy=POLICY, frames=predictions))
    # Join labels only after inference is serialized. Other detections are unlabeled.
    references = {}
    for imported in current['authoritative_imports'].values():
        references.update({r['sample_id']:r for r in read(root/imported/'human-manifest.json')['samples']})
    findings = []
    for pred in predictions:
        row = references[pred['sample_id']]
        if not row['is_player']:
            findings.append(dict(sample_id=row['sample_id'], status='nonplayer_no_geometry',
                note='Cannot attribute other unlabeled detections as false positives'))
            continue
        cx,cy = row['center_px']; radius = row['diameter_px']/2
        target = dict(box=[cx-radius,cy-radius,cx+radius,cy+radius])
        match = _match_center(pred['detections'], [target])['matches']
        result = dict(sample_id=row['sample_id'], agent=row['agent'], split=row['split'],
            observer_enlarged=row['observer_enlarged'], agent_readable=row['agent_readable'],
            human_center=row['center_px'], human_diameter=row['diameter_px'], matched=bool(match))
        if match:
            det = pred['detections'][match[0]['prediction_index']]
            a,b,c,d = det['box']; center = [(a+c)/2,(b+d)/2]
            frame = cv2.imread(str(root/pred['batch']/row['context_path']))
            human = agent_crop(frame,row['center_px'],row['diameter_px'])
            # Hold scale constant to isolate center error; then change scale separately.
            moved = agent_crop(frame,center,row['diameter_px'])
            scaled = agent_crop(frame,center,(c-a+d-b)/2)
            paths = {}
            for key,crop in [('human',human),('detected_center',moved),('detected_box',scaled)]:
                path = output/f'{row["sample_id"]}-{key}.png'
                cv2.imwrite(str(path),cv2.cvtColor(crop['texture_rgb'],cv2.COLOR_RGB2BGR))
                paths[key] = dict(path=str(path.resolve()),sha256=sha(path))
            def mae(crop):
                return float(np.abs(crop['texture_rgb'].astype(float)-human['texture_rgb']).mean())
            result.update(detector_box=det['box'], score=det['score'],
                center_error_px=math.dist(center,row['center_px']),
                diameter_ratio=((c-a+d-b)/2)/row['diameter_px'],
                center_only_texture_mae=mae(moved), center_and_scale_texture_mae=mae(scaled), crops=paths)
        findings.append(result)
    real = [r for r in findings if 'matched' in r]
    found = [r for r in real if r['matched']]
    report = dict(purpose='train_development_diagnostic', independent_acceptance=False,
        predictions_sha256=sha(output/'predictions.json'), reference_index_sha256=sha(root/'CURRENT.json'),
        target_count=len(real), matched_count=len(found),
        center_error_median=float(np.median([r['center_error_px'] for r in found])) if found else None,
        center_error_p95=float(np.percentile([r['center_error_px'] for r in found],95)) if found else None,
        unmatched_by_agent=dict(Counter(r['agent'] for r in real if not r['matched'])), findings=findings,
        limitations=['Partially labeled frames: detection precision cannot be measured',
            'Texture MAE measures input change, not agent classification accuracy',
            'Training sources overlap detector development; no generalization claim'])
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k!='findings'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','candidate','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(parser.parse_args())))
