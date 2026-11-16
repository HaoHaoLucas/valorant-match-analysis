"""Local machine-consistency intervals; no trajectory accuracy acceptance."""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

from .trajectory_point_tracking import file_sha256
from .trajectory_tracking_batch import write_json


def interval_status(left, right, query_id, max_gap=240):
    """A conflict rejects only this query's bracket, never its whole trace."""
    reasons = []
    supported = True
    for check in (left, right):
        points = {p['query_id']: p for p in check.get('points', [])}
        point = points.get(query_id)
        if point:
            reasons.extend(point.get('reasons', []))
        if (not check.get('supported') or point is None or not point.get('model_visible')
                or abs(check.get('candidate_to_observation_delta_ms', float('inf'))) > 105.):
            supported = False
    if reasons:
        return 'rejected_local_machine_conflict', sorted(set(reasons))
    if not supported or right['processing_offset']-left['processing_offset'] > max_gap:
        return 'uncertain_local_machine_support', ['unverified_boundary_or_long_gap']
    return 'development_machine_consistent', []


def run(root):
    root = Path(root)
    old_report = root/'full-round-gate-report.json'
    cli_path, raw_path = root/'cli-tracking-native-pts.json', root/'candidates.json'
    pins = {p.name:file_sha256(p) for p in (old_report, cli_path, raw_path, root/'report.json')}
    prior = json.loads(old_report.read_text(encoding='utf-8'))
    raw = json.loads(raw_path.read_text(encoding='utf-8'))
    cli = json.loads(cli_path.read_text(encoding='utf-8'))
    intervals, indices, frame_offsets = {}, {}, {}
    for direction in ('forward', 'backward'):
        records = raw[direction]
        frame_offsets[direction] = {r['video_ms']: i for i, r in enumerate(records)}
        # Include the independently observed opposite endpoint, which may precede
        # the full-round final native frame by several frames.
        checks = {r['processing_offset']: dict(r) for r in prior['drift_curve'][direction]}
        endpoint = dict(prior['endpoints'][direction])
        endpoint['processing_offset'] = min(range(len(records)), key=lambda i:abs(records[i]['video_ms']-endpoint['video_ms']))
        checks[endpoint['processing_offset']] = endpoint
        checks = [checks[i] for i in sorted(checks)]
        indices[direction] = [r['processing_offset'] for r in checks]
        tracks = {}
        for query_id in records[0]['query_ids']:
            spans = []
            for left, right in zip(checks, checks[1:]):
                status, reasons = interval_status(left, right, query_id)
                spans.append(dict(start_offset=left['processing_offset'], end_offset=right['processing_offset'],
                    start_video_ms=left['video_ms'], end_video_ms=right['video_ms'],
                    start_observation_video_ms=left.get('observation_video_ms'),
                    end_observation_video_ms=right.get('observation_video_ms'), status=status, reasons=reasons))
            tracks[f'tapnextpp:{direction}:{query_id}'] = spans
        intervals[direction] = tracks
    output, counts, per_track = {}, Counter(), {}
    for key, rows in cli.items():
        values = []
        for row in rows:
            direction = row['track_id'].split(':', 2)[1]
            offset = frame_offsets[direction][row['video_ms']]
            spans = intervals[direction][row['track_id']]
            j = min(max(bisect_right(indices[direction], offset)-1, 0), len(spans)-1)
            span = spans[j]
            status, reasons = span['status'], list(span['reasons'])
            if not row['visible'] and status == 'development_machine_consistent':
                status, reasons = 'uncertain_model_visibility', ['model_visibility_unsupported_not_life_state']
            usable = status == 'development_machine_consistent'
            provenance = dict(row['provenance'], development_position_gate='local_machine_consistency_v2',
                local_position_status=status, position_gate_is_accuracy_acceptance=False,
                requires_redetection=not usable, position_gate_interval_index=j,
                position_gate_interval_offsets=[span['start_offset'], span['end_offset']],
                position_gate_interval_video_ms=[span['start_video_ms'], span['end_video_ms']],
                position_gate_report='local-gate-report.json', position_gate_threshold_px=20.,
                position_gate_scope='query_local_adjacent_checks', local_gate_is_accuracy_claim=False)
            values.append(dict(row, usable_for_position=usable, rejection_reason=';'.join(reasons) or None,
                               provenance=provenance))
            counts[status] += 1
            per_track.setdefault(row['track_id'], Counter())[status] += 1
        output[key] = values
    output_path = root/'cli-tracking-native-pts-gated-v2.json'
    write_json(output_path, output)
    report = dict(schema_version='trajectory-local-machine-gate-2', development_only=True,
        accuracy_accepted=False, ground_truth_available=False, life_truth_available=False,
        visibility_is_life_state=False, identity_assignment=False, input_sha256=pins,
        candidate_rows=sum(counts.values()), usable_rows=counts['development_machine_consistent'],
        gated_out_rows=sum(counts.values())-counts['development_machine_consistent'],
        row_status_counts=dict(counts), per_track_status_counts={k:dict(v) for k,v in per_track.items()},
        local_intervals=intervals, maximum_supported_gap_native_frames=240,
        maximum_nearest_observation_delta_ms=105., threshold_px=20.,
        caveats=['Retained intervals are development machine candidates, not accepted reliable positions.',
                 'Each query is rejected only between adjacent checks having its own collision or distance failure.',
                 'Unobserved boundaries, model-invisible rows and gaps above 240 frames are uncertainty.',
                 'Sampling can miss drift between checks; independent endpoint detections are machine estimates, not truth.'],
        gated_cli_tracking_path=str(output_path.resolve()), gated_cli_tracking_sha256=file_sha256(output_path))
    assert all(file_sha256(root/name)==value for name,value in pins.items())
    report['raw_and_previous_reports_unchanged'] = True
    write_json(root/'local-gate-report.json', report)
    print(json.dumps({k:report[k] for k in ('candidate_rows','usable_rows','gated_out_rows','row_status_counts')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', required=True)
    run(parser.parse_args().root)
