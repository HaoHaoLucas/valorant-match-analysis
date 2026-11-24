"""Resumable native-PTS full-round development tracking (never human labels).

Each committed chunk includes the exact recurrent state after its last frame.
Resuming consumes the next frame once, with no overlap or synthetic positions.
Checkpoints are trusted local torch files; do not load third-party batch folders.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from .media_digest import media_sha256

from .trajectory_point_tracking import PointQuery, TapNextPPAdapter, file_sha256
from .trajectory_tracking_canary import export_cli_tracking


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def decode_native(media, start_ms, end_ms, roi):
    """Return actual decoded PTS and BGR crops, never an FPS-derived timeline."""
    import av
    x, y, w, h = map(int, roi)
    frames, timestamps, pts_values = [], [], []
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        time_base = str(stream.time_base)
        container.seek(int(start_ms / 1000 / stream.time_base), stream=stream, backward=True)
        for decoded in container.decode(stream):
            if decoded.pts is None:
                raise RuntimeError('Missing native PTS')
            ms = float(decoded.pts * stream.time_base) * 1000
            if ms < start_ms - .001:
                continue
            if ms > end_ms + .001:
                break
            if timestamps and ms <= timestamps[-1]:
                raise RuntimeError('Nonmonotonic native PTS')
            crop = decoded.to_ndarray(format='bgr24')[y:y+h, x:x+w].copy()
            if crop.shape != (h, w, 3):
                raise ValueError('ROI does not fit decoded frame')
            frames.append(crop)
            timestamps.append(ms)
            pts_values.append(decoded.pts)
    tail_tolerance = timestamps[-1]-timestamps[-2] if len(timestamps) > 1 else 0.001
    if not frames or abs(timestamps[0]-start_ms) > .001 or not (0 <= end_ms-timestamps[-1]+.001 <= tail_tolerance+.001):
        raise RuntimeError('Round bounds do not enclose the expected native PTS')
    return frames, timestamps, pts_values, time_base


def run(args):
    import torch
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    predictions = json.loads(Path(args.predictions).read_text(encoding='utf-8'))
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    bundle = predictions[args.bundle]
    source = config['sources'][args.bundle.split(':')[0]]
    observations = sorted(bundle['observations'], key=lambda o: o['video_ms'])
    first, last = observations[0], observations[-1]
    for anchor in (first, last):
        if not anchor['view_valid'] or not anchor['detections']:
            raise ValueError('Complete-round endpoint lacks real machine observations')
        if anchor['roi_px'] != first['roi_px']:
            raise ValueError('Endpoint ROI changed')
    media = Path(source['media_path'])
    identity = dict(bundle_key=args.bundle, predictions_sha256=file_sha256(args.predictions),
                    config_sha256=file_sha256(args.config), checkpoint_sha256=file_sha256(args.checkpoint),
                    runner_sha256=file_sha256(__file__), adapter_sha256=file_sha256(Path(__file__).with_name('trajectory_point_tracking.py')),
                    export_module_sha256=file_sha256(Path(__file__).with_name('trajectory_tracking_canary.py')),
                    source_commit=subprocess.check_output(['git', '-C', args.source_root, 'rev-parse', 'HEAD'], text=True).strip(),
                    expected_media_sha256=source.get('media_sha256'), media_sha256=media_sha256(media),
                    chunk_frames=args.chunk_frames)
    if identity['expected_media_sha256'] and identity['media_sha256'] != identity['expected_media_sha256']:
        raise RuntimeError('Media hash mismatch')
    if identity['checkpoint_sha256'] != args.expected_sha256:
        raise RuntimeError('Checkpoint hash mismatch')
    run_hash = digest(identity)
    report_path = output/'report.json'
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding='utf-8'))
        if old['run_hash'] != run_hash:
            raise ValueError('Resume identity mismatch; use a new output folder')
    round_info = bundle['rounds'][first['round_uid']]
    frames, times, pts, time_base = decode_native(media, round_info['video_start_ms'], round_info['video_end_ms'], first['roi_px'])
    n = len(frames)
    reverse_anchor_index = min(range(n), key=lambda i: abs(times[i]-last['video_ms']))
    if abs(times[reverse_anchor_index]-last['video_ms']) > .001:
        raise RuntimeError('Reverse observed anchor does not match native PTS')
    report = dict(schema_version='trajectory-tracking-batch-1', status='running', run_hash=run_hash,
                  identity=identity, bundle_key=args.bundle, round_uid=first['round_uid'],
                  development_only=True, accuracy_accepted=False, player_binding_confirmed=False,
                  visibility_is_life_state=False, query_source='machine_candidate',
                  reverse_query_source='independent_machine_detection', timestamp_kind='decoded_native_pts',
                  complete_round_native_decode=True, round_bounds_ms=[round_info['video_start_ms'], round_info['video_end_ms']],
                  reverse_unsupported_tail_frames=n-1-reverse_anchor_index,
                  reverse_unsupported_tail_native_pts=pts[reverse_anchor_index+1:],
                  frames=n, native_pts_time_base=time_base,
                  video_ms=[times[0], times[-1]], anchor_observation_video_ms=[first['video_ms'], last['video_ms']],
                  anchor_observation_ids=[first['obs_id'], last['obs_id']],
                  query_counts=[len(first['detections']), len(last['detections'])], completed_frames={})
    write_json(output/'native-pts.json', dict(pts=pts, video_ms=times, time_base=time_base))
    write_json(report_path, report)
    print(json.dumps(dict(event='decoded', frames=n, interval_ms=report['video_ms'], run_hash=run_hash)), flush=True)
    if args.prepare_only:
        report['status'] = 'prepared_no_inference'
        write_json(report_path, report)
        return report
    tracker = TapNextPPAdapter(args.checkpoint, source_root=args.source_root, device=args.device,
                               expected_sha256=args.expected_sha256)
    report['model'] = tracker.metadata
    directions = [('forward', 1, first), ('backward', -1, last)]
    results = {}
    for name, direction, anchor in directions:
        active = tracker.fork()
        order = list(range(n)) if direction == 1 else list(range(reverse_anchor_index, -1, -1))
        queries = [PointQuery(d['detection_id'], tuple(d['center_px']), frame_index=order[0]) for d in anchor['detections']]
        records, previous_hash = [], None
        directory = output/name
        directory.mkdir(exist_ok=True)
        for chunk_index, begin in enumerate(range(0, len(order), args.chunk_frames)):
            indices = order[begin:begin+args.chunk_frames]
            chunk_hash = digest(dict(run_hash=run_hash, direction=direction, indices=indices,
                                     pts=[pts[i] for i in indices], previous_hash=previous_hash,
                                     queries=[asdict(q) for q in queries]))
            result_path = directory/f'{chunk_index:04d}-{chunk_hash}.json'
            state_path = result_path.with_suffix('.pt')
            if result_path.exists() and state_path.exists():
                chunk = json.loads(result_path.read_text(encoding='utf-8'))
                if chunk['chunk_hash'] != chunk_hash or file_sha256(state_path) != chunk['state_sha256']:
                    raise RuntimeError('Resume chunk corrupted')
                # Local checkpoints contain the original TAPNextTrackingState dataclass.
                snapshot = torch.load(state_path, map_location=args.device, weights_only=False)
                active.state = snapshot['state']
                active.frame_index = snapshot['frame_index']
                active.queries, active.direction, active.shape = queries, direction, frames[0].shape
                if active.frame_index != indices[-1]:
                    raise RuntimeError('Resume state frame mismatch')
                records.extend(chunk['records'])
                print(json.dumps(dict(event='resumed_chunk', direction=name, frames=len(records))), flush=True)
            else:
                chunk_records = []
                for offset, i in enumerate(indices):
                    if args.device.startswith('cuda'):
                        torch.cuda.synchronize()
                    frame_started = time.perf_counter()
                    result = active.start(frames[i], queries, frame_index=i, direction=direction) if begin+offset == 0 else active.step(frames[i], frame_index=i)
                    if args.device.startswith('cuda'):
                        torch.cuda.synchronize()
                    record = result.to_dict()
                    record.update(video_ms=times[i], decoded_video_ms=times[i], native_pts=pts[i],
                                  native_pts_time_base=time_base, source_frame_index=i,
                                  source_frame_index_space='round_relative_native_decode',
                                  round_uid=first['round_uid'], anchor_observation_video_ms=anchor['video_ms'],
                                  inference_seconds=time.perf_counter()-frame_started, development_only=True)
                    chunk_records.append(record)
                temporary = state_path.with_suffix('.pt.tmp')
                torch.save(dict(state=active.state, frame_index=active.frame_index), temporary)
                temporary.replace(state_path)
                chunk = dict(chunk_hash=chunk_hash, state_sha256=file_sha256(state_path), records=chunk_records)
                write_json(result_path, chunk)
                records.extend(chunk_records)
                print(json.dumps(dict(event='committed_chunk', direction=name, frames=len(records), total=n)), flush=True)
            previous_hash = chunk_hash
            report['completed_frames'][name] = len(records)
            report['elapsed_seconds'] = time.perf_counter()-started
            write_json(report_path, report)
        if active.frame_index != order[-1] or len(records) != len(order):
            raise RuntimeError('Direction incomplete')
        results[name] = records
        active.reset()
    candidates = dict(schema_version='trajectory-tracking-candidates-1', bundle_key=args.bundle,
                      round_uid=first['round_uid'], development_only=True, accuracy_accepted=False,
                      anchor_observation_id=first['obs_id'], reverse_anchor_observation_id=last['obs_id'],
                      roi_px=first['roi_px'], query_source='machine_candidate',
                      player_uids={d['detection_id']: None for o in (first, last) for d in o['detections']}, **results)
    write_json(output/'candidates.json', candidates)
    write_json(output/'cli-tracking-native-pts.json', export_cli_tracking(candidates, bundle, source))
    diagnostics = {}
    for name, direction, anchor in directions:
        rows = results[name]
        diagnostics[name] = dict(frames=len(rows), visibility_rate=float(np.mean([r['visible'] for r in rows])),
                                inference_seconds=sum(r['inference_seconds'] for r in rows),
                                is_accuracy_metric=False)
        by_index = {r['frame_index']: r for r in rows}
        for label, i in [('first', 0), ('mid', n//2), ('last', n-1)]:
            image = frames[i].copy()
            if i not in by_index:
                cv2.putText(image, 'reverse unsupported: no observed anchor', (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1)
                cv2.imwrite(str(output/f'{name}-{label}-overlay.png'), image)
                continue
            row = by_index[i]
            for j, xy in enumerate(row['xy']):
                point = tuple(np.rint(xy).astype(int))
                color = (0, 255, 0) if row['visible'][j] else (0, 0, 255)
                cv2.circle(image, point, 5, color, 1)
                cv2.putText(image, str(j), point, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            cv2.putText(image, f'{name} native PTS {pts[i]} dev', (3, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            cv2.imwrite(str(output/f'{name}-{label}-overlay.png'), image)
    report.update(status='completed_real_full_round_tracking', tracking_used=True,
                  independent_forward_reverse_state=True, diagnostics=diagnostics,
                  candidate_path=str(output/'candidates.json'), cli_tracking_path=str(output/'cli-tracking-native-pts.json'),
                  candidate_sha256=file_sha256(output/'candidates.json'),
                  cli_tracking_sha256=file_sha256(output/'cli-tracking-native-pts.json'),
                  total_seconds=time.perf_counter()-started)
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    for argument in ('predictions', 'config', 'bundle', 'checkpoint', 'source-root', 'expected-sha256', 'output'):
        parser.add_argument('--'+argument, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--chunk-frames', type=int, default=240)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.chunk_frames < 1:
        parser.error('chunk-frames must be positive')
    run(args)


if __name__ == '__main__':
    main()
