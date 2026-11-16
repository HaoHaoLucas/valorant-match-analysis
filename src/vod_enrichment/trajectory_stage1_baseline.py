"""Independent detector baseline: freeze predictions before opening references."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from . import store
from .trajectory_stage1_identity import read, digest


def run(preflight, output, device='cpu', candidate=None):
    import cv2
    from .trajectory_stage1_video import _load_detector, _detect
    pre = read(preflight)
    output = Path(output)
    if output.exists():
        raise ValueError('Baseline output must be a new directory')
    pins = pre['provenance']
    for name in ('snapshot', 'selection', 'stage0_manifest', 'weights', 'candidate', 'backup'):
        if digest(pins[name]['path']) != pins[name]['sha256']:
            raise ValueError(f'Preflight input drift: {name}')
    # Verify backup contents, not just the receipt itself.
    receipt = read(pins['backup']['path'])
    backup_root = Path(pins['backup']['path']).parent
    backup_audit = []
    for record in receipt['files']:
        path = (backup_root / record['path']).resolve()
        if not path.is_relative_to(backup_root.resolve()):
            raise ValueError('Backup path escapes root')
        if not path.is_file() or digest(path) != record['sha256']:
            raise ValueError(f'Backup content mismatch: {path}')
        backup_audit.append(record['path'])
    stage0 = Path(pins['selection']['path']).parent
    selection = read(pins['selection']['path'])
    candidate_path = Path(candidate) if candidate else Path(pins['candidate']['path'])
    candidate = read(candidate_path)
    model = _load_detector(candidate)
    predictions = []
    # No RIB adapter, projected boxes, ring proposals or reference labels here.
    for frame in selection['rows']:
        if frame['kind'] != 'frame':
            continue
        path = stage0 / frame['image_path']
        if digest(path) != frame['image_sha256']:
            raise ValueError('Evaluation image changed')
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('Evaluation image unavailable')
        predictions.append(dict(id=frame['id'], map_id=frame['map_id'],
            round_num=frame['round_num'], review_group=frame['review_group'],
            video_ms=frame['video_ms'], image_sha256=frame['image_sha256'],
            detections=_detect(model, image, device)))
        print(f"[baseline] {len(predictions)} {frame['id']}", flush=True)
    if len(predictions) != 100:
        raise ValueError('Expected exactly 100 original-PTS images')
    output.mkdir(parents=True)
    store.atomic_json(output/'predictions.json', dict(version='stage1-independent-detector-1',
        model=dict(path=candidate['weights'],sha256=candidate['model_sha256']),
        candidate_sha256=digest(candidate_path), selection=pins['selection'], frames=predictions,
        hints_enabled=False, reference_read_during_inference=False,
        image_source='hash-verified Stage 0 original-PTS minimap images'))
    prediction_hash = digest(output/'predictions.json')
    # References enter only after immutable detector predictions have been saved.
    from .player_icon_circle_v2 import _match_center, _summary_from_counts
    snapshot = read(pins['snapshot']['path'])
    groups = defaultdict(list)
    findings = []
    for frame in predictions:
        review = snapshot['reviews']['rows'][frame['id']]
        targets = [dict(box=a['box']) for a in review.get('annotations', []) if a.get('center_readable')]
        unreadable = [a['box'] for a in review.get('annotations', []) if not a.get('center_readable')]
        match = _match_center(frame['detections'], targets)
        # Unreadable player regions cannot fairly establish false positives.
        ignored, fp = [], []
        matched_indices = {m['prediction_index'] for m in match['matches']}
        for index in set(range(len(frame['detections']))) - matched_indices:
            box = frame['detections'][index]['box']
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            (ignored if any(a <= cx <= c and b <= cy <= d for a,b,c,d in unreadable) else fp).append(index)
        row = dict(id=frame['id'], map_id=frame['map_id'], round_num=frame['round_num'],
            video_ms=frame['video_ms'], review_group=frame['review_group'],
            tp=len(match['matches']), fp=len(fp), fn=match['fn'],
            center_errors_px=[m['distance_px'] for m in match['matches']],
            ignored_unreadable=len(ignored), false_positive_indices=fp,
            skill_confusion='requires_human_error_type_review')
        findings.append(row)
        for key in ('all', frame['map_id'], frame['map_id']+':'+frame['review_group']):
            groups[key].append(row)
    metrics = {}
    for key, rows in groups.items():
        counts = {k: sum(r[k] for r in rows) for k in ('tp','fp','fn')}
        errors = [e for r in rows for e in r['center_errors_px']]
        metrics[key] = dict(_summary_from_counts(**counts, errors=errors),
            frames=len(rows), false_positives_per_frame=counts['fp']/len(rows),
            training_source_diagnostic=key.startswith('270'))
    report = dict(version='stage1-independent-baseline-1', predictions_sha256=prediction_hash,
        reference=pins['snapshot'], metrics=metrics, findings=findings,
        backup_files_verified=len(backup_audit),
        limitations=['Skill confusion needs human error typing',
                    '270 source results are diagnostics, not independent generalization',
                    'Center-unreadable regions mask unmatched predictions only'], stage1_complete=False)
    if digest(output/'predictions.json') != prediction_hash:
        raise ValueError('Frozen predictions changed during evaluation')
    store.atomic_json(output/'baseline.json', report)
    return report


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--candidate',type=Path)
    report = run(**vars(parser.parse_args(argv)))
    print(json.dumps(report['metrics'], indent=2))


def curves(baseline, candidate, output):
    """Measured high-confidence PR curves from already frozen predictions.

    This is explicitly truncated at the stored detector cutoff (0.25); it
    cannot characterize lower-confidence recall or select such a working point.
    Only 274 development labels participate in candidate selection.
    """
    from .player_icon_circle_v2 import _match_center,_summary_from_counts
    from .trajectory_stage1_experiments import detector_gate
    import math
    reports={name:read(Path(path)/'baseline.json') for name,path in
             (('baseline',baseline),('candidate',candidate))}
    frames={}
    for name,path in (('baseline',baseline),('candidate',candidate)):
        p=Path(path)/'predictions.json'
        if digest(p)!=reports[name]['predictions_sha256']:
            raise ValueError('Frozen detector predictions changed')
        frames[name]=read(p)['frames']
    reference=reports['baseline']['reference']
    if reference!=reports['candidate']['reference'] or digest(reference['path'])!=reference['sha256']:
        raise ValueError('Curve comparison requires identical frozen reference')
    labels=read(reference['path'])['reviews']['rows']
    result={}
    for name,records in frames.items():
        points=[]
        for threshold in (.25,.3,.4,.5,.6,.7,.8,.9):
            tp=fp=fn=count=0;errors=[]
            for record in records:
                if record['map_id']!='274-m2':
                    continue
                count+=1
                targets=labels[record['id']]['annotations']
                readable=[dict(box=a['box']) for a in targets if a.get('center_readable')]
                unreadable=[a['box'] for a in targets if not a.get('center_readable')]
                detections=[d for d in record['detections'] if d['score']>=threshold]
                m=_match_center(detections,readable)
                matched={r['prediction_index'] for r in m['matches']}
                tp+=m['tp'];fn+=m['fn'];errors.extend(r['distance_px'] for r in m['matches'])
                for index,d in enumerate(detections):
                    if index in matched:continue
                    a,b,c,e=d['box'];x,y=(a+c)/2,(b+e)/2
                    if not any(a<=x<=c and b<=y<=d for a,b,c,d in unreadable):fp+=1
            summary=_summary_from_counts(tp,fp,fn,errors)
            points.append(dict(summary,threshold=threshold,false_positives_per_frame=fp/count,
                center_p95_px=summary['p95_center_error_px'],evaluation_sha256=reference['sha256']))
        result[name]=points
    gate=detector_gate(result['baseline'][0],[r for r in result['candidate'] if r['center_p95_px'] is not None])
    report=dict(version='stage1-detector-pr-1',curves=result,gate=gate,
        selection_source='274-m2 only',stored_cutoff=.25,
        limitation='PR curve covers thresholds >=0.25 only; no lower-confidence conclusion')
    store.atomic_json(output,report)
    return report


if __name__ == '__main__':
    main()
