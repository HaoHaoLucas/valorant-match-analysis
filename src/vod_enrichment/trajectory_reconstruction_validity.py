"""Evidence-based native view validity, separate from sampled observations.

No nearest-PTS match or forward hold is performed. A cheap image scan supplies
cut/blank diagnostics, not a positive registration or layout certificate.
"""
from __future__ import annotations

import math
from collections import defaultdict


def _key(row):
    rid, pts = row['round_uid'], row['video_ms']
    if not isinstance(rid, str) or not rid or isinstance(pts, bool) or not isinstance(pts, (int, float)) or not math.isfinite(pts) or pts < 0:
        raise ValueError('Validity needs round UID and finite nonnegative native PTS')
    return rid, pts


def _index(rows, name):
    result = {}
    for row in rows:
        key = _key(row)
        if key in result:
            raise ValueError(f'Duplicate {name} round/PTS')
        result[key] = row
    return result


def round_invalid_spans(rounds):
    spans = []
    for rid, context in rounds.items():
        for field in ('invalid_views', 'registration_interruptions'):
            spans.extend(dict(span, round_uid=rid) for span in context.get(field, []))
        for span in context.get('spans', []):
            if span.get('kind') in ('replay', 'missing', 'pause'):
                spans.append(dict(round_uid=rid, start_ms=span['video_start_ms'], end_ms=span['video_end_ms'],
                                  evidence_id=f"clock:{rid}:{span['kind']}:{span['video_start_ms']}"))
    return spans


def build_native_frame_validity(timeline, *, states=(), observations=(), verified_spans=(), native_scan=(), invalid_spans=()):
    """Return native frame validity; all intervals are round-local [start,end).

    Explicit verified spans need verified=True, evidence_id, layout_valid=True,
    registration_valid=True. They apply only to scan-covered frames with cut=False
    and cannot cross an invalid/cut evidence point. Unsampled is unknown, never
    invalid. Exact legacy view_valid=True remains exact evidence, not a span.
    """
    grid = _index(timeline, 'timeline')
    source = _index(states, 'source state')
    obs = _index(observations, 'observation')
    scan = _index(native_scan, 'native scan')
    spans = defaultdict(list)
    invalid_intervals = defaultdict(list)
    barriers = defaultdict(set)
    for interval in invalid_spans:
        start = interval.get('start_ms', interval.get('start_video_ms'))
        end = interval.get('end_ms', interval.get('end_video_ms'))
        if not isinstance(start, (int, float)) or isinstance(start, bool) or not math.isfinite(start) or start < 0:
            raise ValueError('Invalid view interval start')
        if end is not None and (not isinstance(end, (int, float)) or isinstance(end, bool) or not math.isfinite(end) or end <= start):
            raise ValueError('Invalid view interval end')
        invalid_intervals[interval['round_uid']].append((start, end, interval.get('evidence_id', 'declared-invalid-interval')))
        barriers[interval['round_uid']].add(start)
    for span in verified_spans:
        start, end = span['start_ms'], span['end_ms']
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t >= 0 for t in (start, end)) or end <= start:
            raise ValueError('Invalid verified span interval')
        if span.get('verified') is not True or not span.get('evidence_id') or span.get('layout_valid') is not True or span.get('registration_valid') is not True:
            raise ValueError('Verified span requires explicit layout/registration evidence')
        spans[span['round_uid']].append(span)
    for index in (source, obs, scan):
        for (rid, pts), row in index.items():
            if row.get('view_valid') is False or row.get('cut') is True or row.get('layout_valid') is False or row.get('registration_valid') is False:
                barriers[rid].add(pts)
    result = []
    for rid, pts in sorted(grid, key=lambda k: (k[1], k[0])):
        key = rid, pts
        exact = [index[key] for index in (source, obs) if key in index]
        native = scan.get(key, {})
        for field in ('layout_valid', 'registration_valid', 'cut'):
            if native.get(field) is not None and not isinstance(native[field], bool):
                raise ValueError('Validity flags must be bool or null')
        evidence = [str(r.get('evidence_id') or r.get('obs_id') or f'legacy:{rid}:{pts}') for r in exact]
        interval_hits = [e for start, end, e in invalid_intervals[rid] if start <= pts and (end is None or pts < end)]
        evidence.extend(interval_hits)
        if native.get('evidence_id'):
            evidence.append(native['evidence_id'])
        layout, registration, cut = (native.get(f) for f in ('layout_valid', 'registration_valid', 'cut'))
        invalid = bool(interval_hits) or any(row.get('view_valid') is False for row in exact) or layout is False or registration is False or cut is True
        direct = any(row.get('view_valid') is True for row in exact)
        if direct and not invalid:
            layout = registration = True
        usable_spans = [s for s in spans[rid] if s['start_ms'] <= pts < s['end_ms']
                        and not any(s['start_ms'] <= b <= pts for b in barriers[rid])]
        if usable_spans and cut is False and not invalid:
            layout = registration = True
            evidence.extend(s['evidence_id'] for s in usable_spans)
        view = False if invalid else True if layout is True and registration is True else None
        result.append({'round_uid': rid, 'video_ms': pts, 'view_valid': view,
                       'validity': {'layout_valid': layout, 'registration_valid': registration,
                                    'cut': cut, 'observation_available': key in obs,
                                    'evidence_ids': sorted(set(evidence)),
                                    'status': 'invalid' if view is False else 'valid' if view is True else 'unknown'}})
    return result


def scan_native_validity(media_path, *, round_uid, start_ms, end_ms, roi_px,
                         cut_threshold=0.25, black_threshold=2.0, layout_reference=None):
    """CPU decode a bounded interval and retain every original native PTS.

    Mean grayscale change above cut_threshold is a conservative cut *candidate*.
    Nonblank images do not prove minimap layout/registration. When supplied, a
    SHA-bound smoke_layout.template reference enables the existing per-frame
    outline gate. Its machine verdict is not human registration confirmation or
    a spatial accuracy measurement. No player detector, model,
    GPU, downloads, frame arrays on disk, or positive visibility claim is used.
    """
    import av
    import cv2
    import numpy as np

    if not (0 < cut_threshold <= 1 and 0 <= black_threshold < 255 and 0 <= start_ms < end_ms):
        raise ValueError('Invalid scan interval/threshold')
    x, y, width, height = map(int, roi_px)
    if min(x, y) < 0 or min(width, height) <= 0:
        raise ValueError('Invalid scan ROI')
    rows, previous, last_pts = [], None, -1
    with av.open(str(media_path)) as container:
        stream = container.streams.video[0]
        container.seek(max(0, int(start_ms / 1000 / float(stream.time_base))), stream=stream, backward=True)
        for decoded in container.decode(stream):
            if decoded.pts is None:
                raise ValueError('Native scan frame missing source PTS')
            pts = float(decoded.pts * stream.time_base) * 1000
            if pts < start_ms - .001:
                continue
            if pts >= end_ms:
                break
            if pts <= last_pts:
                raise ValueError('Native scan PTS must strictly increase')
            image = decoded.to_ndarray(format='gray')
            crop = image[y:y+height, x:x+width]
            fits = crop.shape == (height, width)
            small = cv2.resize(crop, (64, 64)) if fits else None
            black = bool(fits and np.percentile(small, 99) <= black_threshold)
            delta = float(np.abs(small.astype(float)-previous).mean()/255) if fits and previous is not None else None
            layout_check = None
            if fits and layout_reference is not None:
                from .smoke_layout import check
                bgr = decoded.to_ndarray(format='bgr24')[y:y+height, x:x+width]
                layout_check = check(bgr, layout_reference)
            layout_valid = False if not fits or black else bool(layout_check['coordinate_transform_valid']) if layout_check is not None else None
            rows.append({'round_uid': round_uid, 'video_ms': pts, 'native_pts': decoded.pts,
                         'native_time_base': str(stream.time_base),
                         'layout_valid': layout_valid,
                         'registration_valid': bool(layout_check['coordinate_transform_valid']) if layout_check is not None else None,
                         'cut': delta > cut_threshold if delta is not None else None,
                         'evidence_id': f'native-scan:{round_uid}:{decoded.pts}',
                         'diagnostics': {'roi_fits': fits, 'near_black': black, 'mean_change_fraction': delta,
                                         'cut_threshold': cut_threshold, 'black_threshold': black_threshold,
                                         'positive_layout_certified': layout_valid is True,
                                         'layout_check': layout_check, 'registration_human_confirmed': False,
                                         'spatial_accuracy_measured': False, 'cut_is_candidate': True}})
            previous, last_pts = small.astype(float) if fits else None, pts
    if not rows:
        raise ValueError('No decoded native scan frames')
    return rows
