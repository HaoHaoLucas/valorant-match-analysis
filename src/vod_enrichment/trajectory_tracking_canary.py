"""Bounded real-video TAPNext++ development canary; never produces labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from .trajectory_point_tracking import PointQuery, TapNextPPAdapter, file_sha256


def export_cli_tracking(candidates, bundle, source):
    """Transform crop pixels to registered plot coordinates, keeping identity ambiguous."""
    proposed = {}
    detection_times = {d['detection_id']: o['video_ms']
                       for o in bundle.get('observations', []) for d in o.get('detections', [])}
    for records in [candidates['forward'], candidates['backward']]:
        anchor_state = min(bundle.get('states', []), key=lambda s: abs(s['video_ms']-records[0]['video_ms']), default={})
        for player in anchor_state.get('players', []):
            for detection_id in player.get('detection_ids', []):
                proposed.setdefault(detection_id, []).append(player['player_uid'])
    matrix = np.asarray(source['registration']['homography'], dtype=float)
    roi = candidates['roi_px']
    rows = []
    for direction, records in [('forward', candidates['forward']), ('backward', candidates['backward'])]:
        for record in records:
            # Preserve source evidence float values exactly, not an independently
            # recomputed timestamp differing by a few ULPs.
            native_ms = record['video_ms']
            candidate_ms = record.get('decoded_video_ms', native_ms)
            for j, query_id in enumerate(record['query_ids']):
                point = record['xy'][j]
                transformed = matrix @ np.array([point[0]+roi[0], point[1]+roi[1], 1.0])
                if not np.isfinite(transformed).all() or abs(transformed[2]) < 1e-9:
                    raise RuntimeError('Homography produces invalid plot coordinates')
                position = (transformed[:2]/transformed[2]).tolist()
                rows.append({'candidate_uids': proposed.get(query_id, []),
                    'position': position, 'coordinate_space': 'plot_percent',
                    'video_ms': candidate_ms, 'round_uid': candidates['round_uid'],
                    'track_id': f'tapnextpp:{direction}:{query_id}',
                    'evidence_id': f'tapnextpp:{direction}:{query_id}:{record["source_frame_index"]}',
                    'method': 'tapnextpp', 'visible': record['visible'][j],
                    'anchor': {'round_uid': candidates['round_uid'],
                        'video_ms': detection_times[query_id], 'detection_id': query_id,
                        **({'player_uid': proposed[query_id][0]} if len(proposed.get(query_id, [])) == 1 else {})},
                    'provenance': dict(record['provenance'],
                        query_source='machine_candidate', development_only=True,
                        tracking_visible=record['visible'][j],
                        candidate_uids=proposed.get(query_id, []),
                        anchor_query_source='machine_candidate',
                        fps_computed_video_ms=native_ms, decoded_video_ms=candidate_ms,
                        pts_delta_ms=candidate_ms-native_ms,
                        identity_status='ambiguous', player_binding_confirmed=False,
                        query_id=query_id, anchor_observation_id=(candidates['anchor_observation_id'] if direction == 'forward' else candidates.get('reverse_anchor_observation_id')),
                        registration=source['registration'],
                        reverse_query_source='independent_machine_detection' if direction == 'backward' else None)})
    return {candidates['bundle_key']: rows}


def run(args):
    import torch
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {'schema_version': 'trajectory-tracking-canary-1', 'status': 'running',
              'development_only': True, 'accuracy_accepted': False,
              'query_source': 'machine_candidate', 'player_binding_confirmed': False,
              'visibility_is_life_state': False, 'python': sys.executable,
              'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
              'device': args.device}
    def save():
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    try:
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
        if args.device.startswith('cuda'):
            props = torch.cuda.get_device_properties(args.device)
            report.update(gpu=props.name, gpu_total_bytes=props.total_memory)
            torch.cuda.reset_peak_memory_stats()
        predictions_path, config_path = Path(args.predictions), Path(args.config)
        predictions = json.loads(predictions_path.read_text(encoding='utf-8'))
        config = json.loads(config_path.read_text(encoding='utf-8'))
        bundle_key = args.bundle or next(k for k in predictions if k.endswith(':video_only'))
        bundle = predictions[bundle_key]
        valid = [o for o in bundle['observations'] if o.get('view_valid') and len(o.get('detections', [])) >= args.min_detections]
        anchor = (next(o for o in valid if o['obs_id'] == args.observation_id)
                  if args.observation_id else valid[min(args.observation_index, len(valid)-1)])
        source = config['sources'][bundle_key.split(':')[0]]
        media = Path(source['media_path'])
        report.update(bundle_key=bundle_key, round_uid=anchor['round_uid'],
                      anchor_observation_id=anchor['obs_id'], roi_px=anchor['roi_px'],
                      media_path=str(media), expected_media_sha256=source.get('media_sha256'),
                      predictions_sha256=file_sha256(predictions_path),
                      config_sha256=file_sha256(config_path))
        preprocessing_start = time.perf_counter()
        cap = cv2.VideoCapture(str(media))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise RuntimeError('Cannot decode source video')
        first_frame = round(anchor['video_ms'] * fps / 1000)
        count = max(2, round(args.seconds * fps)+1)
        reverse_anchor = min(valid, key=lambda o: abs(o['video_ms']-(first_frame+count-1)*1000/fps))
        if abs(reverse_anchor['video_ms']-(first_frame+count-1)*1000/fps) > 500/fps:
            raise ValueError('Reverse machine detection must match the final decoded frame within half a frame')
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        x, y, w, h = map(int, anchor['roi_px'])
        frames, video_ms = [], []
        for i in range(count):
            ok, full = cap.read()
            if not ok:
                raise RuntimeError('Video ended inside canary window')
            crop = full[y:y+h, x:x+w].copy()
            if crop.shape != (h, w, 3):
                raise RuntimeError('ROI does not fit decoded frame')
            frames.append(crop)
            video_ms.append((first_frame+i)*1000/fps)
        cap.release()
        import av
        # Match the reconstruction CLI's decoded stream PTS calculation.
        decoded_video_ms = []
        with av.open(str(media)) as container:
            stream = container.streams.video[0]
            container.seek(int(video_ms[0]/1000/stream.time_base), stream=stream, backward=True)
            for decoded in container.decode(stream):
                pts = float(decoded.pts*stream.time_base)*1000
                if pts < video_ms[0]-.001:
                    continue
                if pts > video_ms[-1]+.001:
                    break
                decoded_video_ms.append(pts)
                # Track the exact decoded native frame used to obtain its PTS.
                frames[len(decoded_video_ms)-1] = decoded.to_ndarray(format='bgr24')[y:y+h, x:x+w].copy()
        if len(decoded_video_ms) != count:
            raise RuntimeError('Decoded native PTS do not match selected constant-rate clip')
        if abs(decoded_video_ms[0]-anchor['video_ms']) > .001 or abs(decoded_video_ms[-1]-reverse_anchor['video_ms']) > .001:
            raise RuntimeError('Machine anchor observations do not match native endpoint PTS')
        cv2.imwrite(str(output/'anchor-crop.png'), frames[0])
        for label, index in [('first', 0), ('mid', count//2), ('last', count-1)]:
            cv2.imwrite(str(output/f'{label}-rgb.png'), frames[index])
        queries = [PointQuery(d['detection_id'], tuple(d['center_px']), source='machine_candidate')
                   for d in anchor['detections']]
        reverse_queries = [PointQuery(d['detection_id'], tuple(d['center_px']), frame_index=count-1,
                                     source='machine_candidate') for d in reverse_anchor['detections']]
        report['preprocessing_seconds'] = time.perf_counter()-preprocessing_start
        commit = subprocess.check_output(['git', '-C', str(args.source_root), 'rev-parse', 'HEAD'], text=True).strip()
        report.update(source_commit=commit, fps=fps, frames=count,
                      video_duration_seconds=(count-1)/fps,
                      frame_indices=[first_frame, first_frame+count-1],
                      video_ms=[video_ms[0], video_ms[-1]], query_count=len(queries),
                      center_px_space='native_crop_xy', media_hash_verified=False,
                      frame_decoder='PyAV bgr24', native_pts_ms=decoded_video_ms,
                      anchor_observation_video_ms=anchor['video_ms'],
                      reverse_anchor_observation_video_ms=reverse_anchor['video_ms'],
                      reverse_anchor_observation_id=reverse_anchor['obs_id'],
                      reverse_anchor_source='independent_machine_detection')
        save()
        load_start = time.perf_counter()
        tracker = TapNextPPAdapter(args.checkpoint, source_root=args.source_root, device=args.device,
                                   expected_sha256=args.expected_sha256)
        report.update(model=tracker.metadata, load_seconds=time.perf_counter()-load_start)
        print(json.dumps({'event': 'model_loaded', 'seconds': report['load_seconds']}), flush=True)
        save()
        forward, backward = tracker, tracker.fork()
        forward_records, backward_records = [], []
        timings, per_frame = {}, {}
        for direction, active, records, order in (
                (1, forward, forward_records, range(count)),
                (-1, backward, backward_records, range(count-1, -1, -1))):
            direction_start = time.perf_counter()
            indices = list(order)
            # Each direction starts from its own detector observations and empty cache.
            seeds = queries if direction == 1 else reverse_queries
            frame_timings = []
            # Endpoint outside crop is an explicit failure; do not clip into valid anchors.
            for offset, i in enumerate(indices):
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize()
                frame_started = time.perf_counter()
                result = active.start(frames[i], seeds, frame_index=i, direction=direction) if offset == 0 else active.step(frames[i], frame_index=i)
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize()
                frame_timings.append(time.perf_counter()-frame_started)
                record = result.to_dict()
                record.update(video_ms=video_ms[i], source_frame_index=first_frame+i,
                              decoded_video_ms=decoded_video_ms[i],
                              round_uid=anchor['round_uid'], development_only=True)
                records.append(record)
                if offset == 0 or offset == len(indices)-1:
                    print(json.dumps({'event': 'frame', 'direction': direction, 'frame_index': i}), flush=True)
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            timings[str(direction)] = time.perf_counter()-direction_start
            per_frame[str(direction)] = frame_timings
        # Both states remain live and independently advance; weights alone are shared.
        independent_state = forward.state is not backward.state and forward.frame_index == count-1 and backward.frame_index == 0
        if not independent_state:
            raise RuntimeError('Forward/reverse recurrent states are not independent')
        diagnostics = {}
        for name, records, seeds in [('forward', forward_records, queries), ('backward', backward_records, reverse_queries)]:
            seed_xy = np.asarray([q.xy for q in seeds])
            anchor_errors = np.linalg.norm(np.asarray(records[0]['xy'])-seed_xy, axis=1)
            displacement = np.linalg.norm(np.asarray(records[-1]['xy'])-seed_xy, axis=1)
            diagnostics[name] = {'anchor_error_px_mean': float(anchor_errors.mean()),
                'anchor_error_px_max': float(anchor_errors.max()),
                'endpoint_displacement_px_mean': float(displacement.mean()),
                'endpoint_displacement_px_max': float(displacement.max()),
                'visibility_rate': float(np.mean([r['visible'] for r in records])),
                'is_accuracy_metric': False}
            # OpenCV writes PNG in RGB convention from its BGR input.
            for label, index in [('first', 0), ('mid', count//2), ('last', count-1)]:
                overlay = frames[index].copy()
                r = next(r for r in records if r['frame_index'] == index)
                for j, xy in enumerate(r['xy']):
                    color = (0, 255, 0) if r['visible'][j] else (0, 0, 255)
                    p = tuple(np.rint(xy).astype(int))
                    cv2.circle(overlay, p, 5, color, 1)
                    cv2.putText(overlay, str(j), p, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
                    cv2.drawMarker(overlay, tuple(np.rint(seed_xy[j]).astype(int)), (255, 255, 0), cv2.MARKER_CROSS, 7, 1)
                cv2.putText(overlay, f'{name} {video_ms[index]:.1f}ms development', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1)
                cv2.imwrite(str(output/f'{name}-{label}-overlay.png'), overlay)
        candidates = {'schema_version': 'trajectory-tracking-candidates-1',
                      'development_only': True, 'accuracy_accepted': False,
                      'bundle_key': bundle_key, 'round_uid': anchor['round_uid'],
                      'anchor_observation_id': anchor['obs_id'], 'roi_px': anchor['roi_px'],
                      'reverse_anchor_observation_id': reverse_anchor['obs_id'],
                      'player_uids': {q.query_id: None for q in queries+reverse_queries},
                      'query_source': 'machine_candidate', 'forward': forward_records,
                      'backward': backward_records}
        candidate_path = output/'candidates.json'
        candidate_path.write_text(json.dumps(candidates, indent=2), encoding='utf-8')
        cli_path = output/'cli-tracking.json'
        cli_path.write_text(json.dumps(export_cli_tracking(candidates, bundle, source), indent=2), encoding='utf-8')
        report.update(status='passed_real_inference_canary', tracking_used=True,
                      independent_forward_reverse_state=independent_state,
                      inference_seconds_by_direction=timings,
                      per_frame_gpu_synchronised_wall_seconds=per_frame,
                      per_frame_seconds_percentiles={d: dict(zip(['p50','p95','p99'], np.percentile(v,[50,95,99]).tolist())) for d,v in per_frame.items()},
                      cost_estimate={'unique_frames_assumption': 43628//2,
                          'prediction_frame_records_two_modes': 43628,
                          'shared_model_inference_between_modes': True,
                          'forward_only_seconds': 43628/2 * timings['1']/count,
                          'bidirectional_seconds': 43628/2 * sum(timings.values())/count,
                          'caveat': 'Linear canary extrapolation; excludes video decode, resets, extra windows and GPU contention'},
                      inference_frames_per_second=2*count/sum(timings.values()),
                      development_diagnostics=diagnostics,
                      candidate_path=str(candidate_path.resolve()), candidates_sha256=file_sha256(candidate_path),
                      cli_tracking_path=str(cli_path.resolve()), cli_tracking_sha256=file_sha256(cli_path))
        if args.device.startswith('cuda'):
            report.update(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['total_seconds'] = time.perf_counter()-started
        save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--bundle')
    p.add_argument('--observation-index', type=int, default=25)
    p.add_argument('--observation-id')
    p.add_argument('--min-detections', type=int, default=8)
    p.add_argument('--seconds', type=float, default=1.0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--expected-sha256')
    args = p.parse_args()
    if not 1 <= args.seconds <= 3:
        p.error('--seconds must be between 1 and 3')
    run(args)


if __name__ == '__main__':
    main()
