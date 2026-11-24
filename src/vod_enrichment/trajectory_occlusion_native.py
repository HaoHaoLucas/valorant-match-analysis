"""Anonymous periodic/event reanchored native tracking; frozen detector seeds only.

Completed bidirectional segments are independently resumable. Model visibility,
outline validity, and direction agreement are diagnostics, never life or identity.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import time

from .media_digest import media_sha256


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, separators=(',', ':')), encoding='utf-8')
    temporary.replace(path)


def decode_native_interval(media, start_ms, end_ms, roi):
    """Decode actual native frames inside a time interval, without snapping it.

    Round metadata boundaries need not coincide with a decoded presentation
    timestamp. Retain each original integer PTS and its exact time base; record
    the requested/actual endpoint differences rather than rewriting the clock.
    """
    import av
    if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start_ms, end_ms)) or not 0 <= start_ms < end_ms:
        raise ValueError('Finite increasing native interval required')
    x, y, width, height = map(int, roi)
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError('Positive ROI inside source frame required')
    frames, times, pts = [], [], []
    previous_native, next_native = None, None
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        time_base = str(stream.time_base)
        container.seek(max(0, int(start_ms / 1000 / stream.time_base)), stream=stream, backward=True)
        last_decoded = None
        for decoded in container.decode(stream):
            if decoded.pts is None:
                raise RuntimeError('Missing native PTS')
            moment = float(decoded.pts * stream.time_base) * 1000
            if last_decoded is not None and moment <= last_decoded:
                raise RuntimeError('Nonmonotonic native PTS')
            last_decoded = moment
            if moment < start_ms-.001:
                previous_native = moment
                continue
            if moment > end_ms+.001:
                next_native = moment
                break
            crop = decoded.to_ndarray(format='bgr24')[y:y+height, x:x+width].copy()
            if crop.shape != (height, width, 3):
                raise ValueError('ROI does not fit decoded frame')
            frames.append(crop); times.append(moment); pts.append(decoded.pts)
    if not frames:
        raise RuntimeError('No native PTS inside requested round interval')
    receipt = dict(requested_bounds_ms=[start_ms, end_ms], decoded_native_bounds_ms=[times[0], times[-1]],
        first_native_minus_requested_start_ms=times[0]-start_ms,
        requested_end_minus_last_native_ms=end_ms-times[-1],
        preceding_native_video_ms=previous_native, following_native_video_ms=next_native,
        endpoint_policy='all_actual_decoded_pts_inside_requested_interval_with_0.001ms_float_tolerance',
        native_pts_time_base=time_base, source_clock_modified=False, generated_frames=0)
    return frames, times, pts, time_base, receipt


def plan_segments(observations, timeline, *, periodic_ms=5000., event_cooldown_ms=1000., diameter_px=18.):
    """Choose independent raw detector anchors inside contiguous valid islands."""
    if periodic_ms <= 0 or event_cooldown_ms <= 0 or diameter_px <= 0:
        raise ValueError('Positive segment planning parameters required')
    times = [r['video_ms'] for r in timeline]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Strictly increasing native timeline required')
    anchors = {}
    for obs in sorted(observations, key=lambda o: o['video_ms']):
        if obs.get('view_valid') is not True or not obs.get('detections'):
            continue
        i = bisect.bisect_left(times, obs['video_ms']-.001)
        if i < len(times) and abs(times[i]-obs['video_ms']) <= .001 and timeline[i].get('view_valid') is True:
            anchors[i] = obs
    islands, current = [], []
    for i, frame in enumerate(timeline):
        cut = frame.get('validity', {}).get('cut') is True
        if frame.get('view_valid') is not True or cut:
            if current:
                islands.append(current); current = []
            continue
        current.append(i)
    if current:
        islands.append(current)
    segments = []
    for island in islands:
        available = [i for i in island if i in anchors]
        if len(available) < 2:
            continue
        selected = [(available[0], 'island_start')]
        previous = anchors[available[0]]
        for i in available[1:-1]:
            obs = anchors[i]
            points = [d['center_px'] for d in obs['detections']]
            overlap = any(math.dist(a, b) < diameter_px for j, a in enumerate(points) for b in points[j+1:])
            deficit = len(obs['detections']) < len(previous['detections'])
            elapsed = times[i]-times[selected[-1][0]]
            if elapsed >= periodic_ms or (elapsed >= event_cooldown_ms and (overlap or deficit)):
                selected.append((i, 'periodic' if elapsed >= periodic_ms else 'overlap_or_count_drop'))
            previous = obs
        selected.append((available[-1], 'island_end'))
        for (a, reason_a), (b, reason_b) in zip(selected, selected[1:]):
            if anchors[a]['roi_px'] != anchors[b]['roi_px']:
                continue
            segments.append(dict(segment_id=f'segment-{len(segments):04d}', start_index=a, end_index=b,
                                 start_video_ms=times[a], end_video_ms=times[b],
                                 forward_anchor=anchors[a], backward_anchor=anchors[b],
                                 anchor_reasons=[reason_a, reason_b]))
    return segments


def export_segment(segment, records, timeline, source, *, agreement_px=9.):
    """Keep original direction coordinates and gate a unique mutual spatial pair."""
    import numpy as np

    matrix = np.asarray(source['registration']['homography'], dtype=float)
    roi = segment['forward_anchor']['roi_px']
    rid = segment['forward_anchor']['round_uid']
    by_direction = {direction: {r['source_frame_index']: r for r in rows}
                    for direction, rows in records.items()}
    seed_ok = {}
    for direction, anchor_name in (('forward', 'forward_anchor'), ('backward', 'backward_anchor')):
        anchor = segment[anchor_name]
        rows = records[direction]
        first = rows[0]
        seeds = {d['detection_id']: d['center_px'] for d in anchor['detections']}
        seed_ok[direction] = {qid: math.dist(xy, seeds[qid]) <= agreement_px
                              for qid, xy in zip(first['query_ids'], first['xy'])}

    def nearest(point, points):
        distances = sorted((math.dist(point, xy), j) for j, xy in enumerate(points))
        if not distances or distances[0][0] > agreement_px:
            return None
        if len(distances) > 1 and abs(distances[1][0]-distances[0][0]) < .001:
            return None
        return distances[0][1]

    output = []
    for direction, other_direction in (('forward', 'backward'), ('backward', 'forward')):
        anchor = segment[direction+'_anchor']
        for row in records[direction]:
            index = row['source_frame_index']
            other = by_direction[other_direction].get(index)
            for j, (qid, point) in enumerate(zip(row['query_ids'], row['xy'])):
                transformed = matrix @ np.array([point[0]+roi[0], point[1]+roi[1], 1.])
                finite = bool(np.isfinite(transformed).all() and abs(transformed[2]) > 1e-9)
                position = (transformed[:2]/transformed[2]).tolist() if finite else None
                inside = bool(finite and 0 <= point[0] < roi[2] and 0 <= point[1] < roi[3]
                              and all(0 <= v <= 100 for v in position))
                pair = nearest(point, other['xy']) if other else None
                mutual = pair is not None and nearest(other['xy'][pair], row['xy']) == j
                agreed = bool(mutual and other['visible'][pair]
                              and seed_ok[other_direction][other['query_ids'][pair]])
                valid = timeline[index].get('view_valid') is True
                geometry = bool(row['visible'][j] and inside and seed_ok[direction][qid] and valid)
                usable = bool(geometry and agreed)
                track_id = f'{segment["segment_id"]}:{direction}:{qid}'
                output.append(dict(candidate_id=f'{track_id}:{row["native_pts"]}', track_id=track_id,
                    round_uid=rid, video_ms=row['video_ms'], native_pts=row['native_pts'],
                    center_px=list(point), position=position, coordinate_space='plot_percent',
                    usable_for_position=usable, usable_for_group_geometry=geometry,
                    support_reason='independent_directions_agree' if usable else
                                   'anonymous_group_geometry_only_direction_ambiguous' if geometry else 'native_tracking_gate_rejected',
                    visible=bool(row['visible'][j]),
                    evidence_id=f'native-track:{rid}:{track_id}:{row["native_pts"]}',
                    anchor=dict(detection_id=qid, video_ms=anchor['video_ms'], round_uid=rid),
                    provenance=dict(method='periodic_event_reanchored_tapnextpp', direction=direction,
                        segment_id=segment['segment_id'], query_id=qid, anchor_spatial_verified=seed_ok[direction][qid],
                        native_valid=valid, inside_bounds=inside, independent_direction_agreement=agreed,
                        direction_disagreement_px=math.dist(point, other['xy'][pair]) if pair is not None else None,
                        identity_status='anonymous', human_confirmed=False, accuracy_accepted=False)))
    return output


def run(args):
    import torch
    from .trajectory_point_tracking import TapNextPPAdapter, PointQuery, file_sha256
    from .trajectory_reconstruction_validity import scan_native_validity, build_native_frame_validity
    from .trajectory_compact_association import declared_invalid_spans
    from .smoke_layout import template
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    predictions, config = _read(args.predictions), _read(args.config)
    keys = args.bundle or list(predictions)
    identity = dict(predictions_sha256=file_sha256(args.predictions), config_sha256=file_sha256(args.config),
                    checkpoint_sha256=file_sha256(args.checkpoint), runner_sha256=file_sha256(__file__),
                    adapter_sha256=file_sha256(Path(__file__).with_name('trajectory_point_tracking.py')),
                    validity_sha256=file_sha256(Path(__file__).with_name('trajectory_reconstruction_validity.py')),
                    layout_sha256=file_sha256(Path(__file__).with_name('smoke_layout.py')),
                    periodic_ms=args.periodic_ms, event_cooldown_ms=args.event_cooldown_ms,
                    agreement_px=args.agreement_px)
    if identity['checkpoint_sha256'] != args.expected_sha256:
        raise ValueError('Checkpoint SHA mismatch')
    run_hash = _digest(identity)
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    old = _read(root/'manifest.json') if (root/'manifest.json').exists() else None
    if old and old['run_hash'] != run_hash:
        raise ValueError('Resume identity changed; use another output directory')
    manifest = dict(schema_version='trajectory-occlusion-native-1', run_hash=run_hash, identity=identity,
                    status='preparing' if args.prepare_only else 'running', rounds={},
                    accuracy_accepted=False, reference_labels_read=False, training_performed=False)
    _write(root/'manifest.json', manifest)
    tracker = None
    for key in keys:
        bundle = predictions[key]; mid, rid, _ = key.split(':'); source = config['sources'][mid]
        directory = root/mid/rid; directory.mkdir(parents=True, exist_ok=True)
        media = Path(source['media_path'])
        media_hash = media_sha256(media)
        if source.get('media_sha256') and source['media_sha256'] != media_hash:
            raise ValueError('Source media SHA mismatch')
        observations = sorted(bundle['observations'], key=lambda r: r['video_ms'])
        roi = observations[0]['roi_px']; info = bundle['rounds'][rid]
        frames, times, pts, time_base, interval_receipt = decode_native_interval(
            media, info['video_start_ms'], info['video_end_ms'], roi)
        registration = source['registration']
        map_name = source.get('map_name') or ('split' if 'split' in rid else 'haven' if 'haven' in rid else None)
        if not map_name:
            raise ValueError('Map name required for native template validity')
        reference = template(map_name, registration, repo=Path(args.repo_root))
        scan = scan_native_validity(media, round_uid=rid, start_ms=times[0], end_ms=times[-1]+.001,
                                    roi_px=roi, layout_reference=reference)
        timeline = build_native_frame_validity([dict(round_uid=rid, video_ms=t) for t in times],
                     observations=observations, native_scan=scan, invalid_spans=declared_invalid_spans(bundle))
        segments = plan_segments(observations, timeline, periodic_ms=args.periodic_ms,
                                 event_cooldown_ms=args.event_cooldown_ms,
                                 diameter_px=source.get('avatar_diameter_px', 18.))
        _write(directory/'native-pts.json', dict(pts=pts, video_ms=times, time_base=time_base))
        _write(directory/'native-interval.json', interval_receipt)
        _write(directory/'native-validity.json', timeline)
        _write(directory/'native-scan.json', scan)
        _write(directory/'segments.json', segments)
        supported = {i for s in segments for i in range(s['start_index'], s['end_index']+1)}
        report = dict(bundle_key=key, frames=len(frames), segments=len(segments),
                      supported_native_frames=len(supported), unsupported_native_frames=len(frames)-len(supported),
                      unsupported_tail_frames=len(frames)-1-max(supported) if supported else len(frames),
                      status='prepared_no_inference', completed_segments=0, media_sha256=media_hash,
                      native_interval=interval_receipt,
                      candidates_path=str((directory/'tracking.json').resolve()),
                      raw_candidates_path=str((directory/'tracking.json').resolve()),
                      native_validity_path=str((directory/'native-validity.json').resolve()))
        manifest['rounds'][key] = report; _write(root/'manifest.json', manifest)
        print(json.dumps(dict(event='round_prepared', **report)), flush=True)
        if args.prepare_only:
            continue
        if tracker is None:
            tracker = TapNextPPAdapter(args.checkpoint, source_root=args.source_root, device=args.device,
                                      expected_sha256=args.expected_sha256)
        all_rows = []
        for segment in segments:
            segment_hash = _digest(dict(run_hash=run_hash, media_sha256=media_hash, segment=segment,
                                       pts=pts[segment['start_index']:segment['end_index']+1],
                                       validity=timeline[segment['start_index']:segment['end_index']+1]))
            completed = directory/'segments'/f'{segment["segment_id"]}-{segment_hash}.json'
            receipt = completed.with_suffix('.receipt.json')
            if completed.exists() and receipt.exists():
                saved = _read(receipt)
                if saved.get('sha256') != file_sha256(completed):
                    raise ValueError('Corrupted completed native segment')
                candidates = _read(completed)['candidates']
                print(json.dumps(dict(event='segment_resumed', bundle=key, segment=segment['segment_id'])), flush=True)
            else:
                records = {}
                for direction, step, anchor_name in (('forward', 1, 'forward_anchor'), ('backward', -1, 'backward_anchor')):
                    active = tracker.fork(); anchor = segment[anchor_name]
                    indices = list(range(segment['start_index'], segment['end_index']+1))
                    if step == -1:
                        indices.reverse()
                    queries = [PointQuery(d['detection_id'], tuple(d['center_px']), frame_index=indices[0])
                               for d in anchor['detections']]
                    rows = []
                    for offset, i in enumerate(indices):
                        result = active.start(frames[i], queries, frame_index=i, direction=step) if offset == 0 else active.step(frames[i], frame_index=i)
                        record = result.to_dict(); record.update(video_ms=times[i], native_pts=pts[i],
                                    source_frame_index=i, native_time_base=time_base)
                        rows.append(record)
                    records[direction] = rows; active.reset()
                candidates = export_segment(segment, records, timeline, source, agreement_px=args.agreement_px)
                _write(completed, dict(segment_hash=segment_hash, segment=segment, records=records, candidates=candidates))
                _write(receipt, dict(sha256=file_sha256(completed), segment_hash=segment_hash))
                print(json.dumps(dict(event='segment_completed', bundle=key, segment=segment['segment_id'],
                                      native_frames=segment['end_index']-segment['start_index']+1)), flush=True)
            all_rows.extend(candidates)
            report['completed_segments'] += 1
            _write(root/'manifest.json', manifest)
        _write(directory/'tracking.json', {key: all_rows})
        report.update(status='completed_native_bidirectional_segments', candidates=len(all_rows),
                      usable_candidates=sum(r['usable_for_position'] for r in all_rows),
                      tracking_sha256=file_sha256(directory/'tracking.json'))
        _write(root/'manifest.json', manifest)
        del frames, all_rows, scan
    manifest['status'] = 'prepared_no_inference' if args.prepare_only else 'completed'
    _write(root/'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    for field in ('predictions', 'config', 'checkpoint', 'source-root', 'expected-sha256', 'output'):
        parser.add_argument('--'+field, required=True)
    parser.add_argument('--bundle', action='append')
    parser.add_argument('--repo-root', default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--periodic-ms', type=float, default=5000.)
    parser.add_argument('--event-cooldown-ms', type=float, default=1000.)
    parser.add_argument('--agreement-px', type=float, default=9.)
    parser.add_argument('--prepare-only', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
