"""Machine-consistency diagnostics for full rounds; no life or identity truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from .trajectory_point_tracking import file_sha256
from .trajectory_tracking_batch import write_json


def check_frame(record, observation, direction, label, limit):
    xy = np.asarray(record['xy'])
    detections = observation['detections']
    if not observation['view_valid'] or not detections:
        return dict(label=label, video_ms=record['video_ms'], observation_id=observation['obs_id'],
                    supported=False, reason='machine_observation_unavailable'), {}
    distances = np.linalg.norm(xy[:, None]-np.asarray([d['center_px'] for d in detections])[None, :], axis=-1)
    nearest, best = distances.argmin(axis=1), distances.min(axis=1)
    visible = np.asarray(record['visible'], dtype=bool)
    counts = np.bincount(nearest[visible], minlength=len(detections))
    all_counts = np.bincount(nearest, minlength=len(detections))
    points, triggers = [], {}
    for j, query_id in enumerate(record['query_ids']):
        reasons = []
        if visible[j]:
            if counts[nearest[j]] > 1:
                reasons.append('visible_many_to_one_machine_detection_conflict')
            if best[j] > limit:
                reasons.append('visible_machine_detection_distance_exceeds_icon_scale')
        point = dict(query_id=query_id, model_visible=bool(visible[j]), distance_px=float(best[j]),
                     nearest_detection_id=detections[int(nearest[j])]['detection_id'],
                     visible_tracks_nearest_to_detection=int(counts[nearest[j]]), reasons=reasons)
        points.append(point)
        if reasons:
            triggers[f'tapnextpp:{direction}:{query_id}'] = dict(point, label=label,
                candidate_video_ms=record['video_ms'], observation_video_ms=observation['video_ms'],
                observation_id=observation['obs_id'], native_pts=record['native_pts'])
    return dict(label=label, supported=True, video_ms=record['video_ms'], native_pts=record['native_pts'],
                observation_video_ms=observation['video_ms'], observation_id=observation['obs_id'],
                candidate_to_observation_delta_ms=record['video_ms']-observation['video_ms'],
                all_track_collision_excess=int(np.maximum(all_counts-1, 0).sum()),
                visible_track_collision_excess=int(np.maximum(counts-1, 0).sum()),
                visible_query_count=int(visible.sum()), detector_count=len(detections),
                visible_distance_max_px=float(best[visible].max()) if visible.any() else None,
                points=points), triggers


def run(root, predictions_path, stride=240, limit=20.):
    root = Path(root)
    raw_path, cli_path = root/'candidates.json', root/'cli-tracking-native-pts.json'
    before = {p.name:file_sha256(p) for p in (raw_path, cli_path, root/'report.json')}
    raw = json.loads(raw_path.read_text(encoding='utf-8'))
    cli = json.loads(cli_path.read_text(encoding='utf-8'))
    bundle = json.loads(Path(predictions_path).read_text(encoding='utf-8'))[raw['bundle_key']]
    observations = bundle['observations']
    by_id = {o['obs_id']: o for o in observations}
    curves, endpoints, rejected = {}, {}, {}
    for direction, endpoint_id in [('forward', raw['reverse_anchor_observation_id']), ('backward', raw['anchor_observation_id'])]:
        records = raw[direction]
        endpoint = by_id[endpoint_id]
        record = min(records, key=lambda r: abs(r['video_ms']-endpoint['video_ms']))
        endpoints[direction], triggers = check_frame(record, endpoint, direction, 'opposite_observed_endpoint', limit)
        for key, trigger in triggers.items():
            rejected.setdefault(key, []).append(trigger)
        curve = []
        for i in sorted(set([0, len(records)-1]+list(range(0, len(records), stride)))):
            record = records[i]
            observation = min(observations, key=lambda o: abs(o['video_ms']-record['video_ms']))
            diagnostic, triggers = check_frame(record, observation, direction, f'processing_offset_{i}', limit)
            diagnostic['processing_offset'] = i
            curve.append(diagnostic)
            for key, trigger in triggers.items():
                rejected.setdefault(key, []).append(trigger)
        curves[direction] = curve
    output, rejected_rows, invisible_rows = {}, 0, 0
    for key, rows in cli.items():
        gated = []
        for row in rows:
            triggers = rejected.get(row['track_id'], [])
            usable = not triggers and row['visible']
            reasons = sorted({reason for t in triggers for reason in t['reasons']})
            if not row['visible']:
                reasons.append('model_visibility_unsupported')
                invisible_rows += 1
            gated.append(dict(row, usable_for_position=bool(usable), rejection_reason=';'.join(reasons) or None,
                provenance=dict(row['provenance'], development_position_gate='full_round_machine_consistency_v1',
                    position_gate_is_accuracy_acceptance=False, requires_redetection=not usable,
                    position_gate_trigger=triggers[0] if triggers else None,
                    position_gate_trigger_count=len(triggers),
                    position_gate_all_triggers_ref='full-round-gate-report.json:rejected_tracks:'+row['track_id'],
                    rejection_scope='entire_directional_track_for_visible_consistency_failure')))
            rejected_rows += not usable
        output[key] = gated
    gated_path = root/'cli-tracking-native-pts-gated.json'
    write_json(gated_path, output)
    report = dict(schema_version='full-round-machine-consistency-gate-1', development_only=True,
        accuracy_accepted=False, ground_truth_available=False, identity_assignment=False,
        visibility_is_life_state=False, life_truth_available=False, input_sha256=before,
        candidate_rows=sum(map(len, cli.values())), gated_out_rows=int(rejected_rows),
        usable_rows=sum(map(len, cli.values()))-int(rejected_rows),
        model_invisible_rows=invisible_rows, rejected_directional_tracks=len(rejected),
        stride_native_frames=stride, distance_limit_px=limit,
        caveats=['Nearest detections are machine estimates; they do not establish accuracy or player identity.',
                 'Forward starts with ten queries and reverse with four surviving endpoint detections; no life ground truth exists.',
                 'Collision gating counts model-visible tracks only. Invisible traces cannot establish death.',
                 'Any sampled visible consistency failure conservatively rejects its whole directional trace.',
                 'A 240-native-frame sample can miss drift between samples. No automatic acceptance is implied.'],
        endpoints=endpoints, drift_curve=curves, rejected_tracks=rejected,
        gated_cli_tracking_path=str(gated_path.resolve()), gated_cli_tracking_sha256=file_sha256(gated_path))
    assert all(file_sha256(root/name) == sha for name, sha in before.items())
    report['raw_inputs_unchanged'] = True
    write_json(root/'full-round-gate-report.json', report)
    # Simple static diagnostic plot, not an accuracy plot.
    canvas = np.full((520, 1100, 3), 255, dtype=np.uint8)
    for name, color in [('forward', (200, 80, 0)), ('backward', (0, 100, 200))]:
        curve = sorted(curves[name], key=lambda r:r['video_ms'])
        valid = [r for r in curve if r.get('visible_distance_max_px') is not None]
        start = raw['forward'][0]['video_ms']; duration = raw['forward'][-1]['video_ms']-start
        points = [(int(50+(r['video_ms']-start)/duration*1000), int(450-min(r['visible_distance_max_px'], 200)/200*350)) for r in valid]
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points)], False, color, 2)
        cv2.putText(canvas, name, (60, 30 if name=='forward' else 55), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1)
    cv2.line(canvas, (50, 415), (1050, 415), (50,50,50), 1)
    cv2.putText(canvas, 'Visible nearest-det MAX px (clipped 200); horizontal line=20px; 240-frame samples', (50, 485), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,0), 1)
    cv2.imwrite(str(root/'machine-drift-curve.png'), canvas)
    print(json.dumps({k:report[k] for k in ['candidate_rows','gated_out_rows','usable_rows','rejected_directional_tracks','raw_inputs_unchanged']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--predictions', required=True)
    args = parser.parse_args()
    run(args.root, args.predictions)
