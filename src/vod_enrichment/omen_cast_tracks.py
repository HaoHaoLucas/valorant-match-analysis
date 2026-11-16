"""Cast-triggered native-PTS evidence; no historical timing model is imported.

Origins restrict discovery, not truth. Shared tracks retain every compatible
cast, and a stopped broadcast marker is never an activation measurement.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.team_analysis.minimap import rib_to_plot
from . import store
from .alignment import segments_from, map_time
from .attribution_features import inverse_points, colour_masks, overview_edges
from .media import frames
from .omen_flight import load_template, motion_summary, _signature
from .omen_detector import candidates, fingerprint as detector_fingerprint, configuration as detector_configuration
from .pipeline import round_header_visible
from .replay import context, load_replay, REPO
from .skill_events import _round_events
from .smoke_centers import measure
from .storage import cache_root
from .vision import project

VERSION = 'omen-cast-tracks-3'
MAPS = ('270-m1', '270-m2', '274-m1', '274-m2')
PARAMS = dict(origin_radius=60, direct_radius=20, occluded_origin_radius=35, corridor_px=15,
              strong_score=.61, weak_score=.50, max_gap_ms=100,
              max_speed_px_s=200, stop_ms=300, stop_radius_px=2,
              before_ms=250, after_ms=3500, extension_ms=8000,
              body_after_ms=2500, body_radius_px=3, recovery_ms=250,
              direction_window_ms=200, max_short_missing_frames=2, max_missing_fraction=.05)


def requests(casts, config, alignment, geometry):
    segments = segments_from(alignment)
    x, y, _, _ = config['minimap']['rect']
    result = []
    for cast in casts:
        item = {**cast, 'diagnostics': [], 'origin_px': None, 'live_frames': 0,
                'colour_votes': [], 'colour_vote_last_ms': None}
        pos = cast.get('cast_pos_rib')
        if pos:
            p = rib_to_plot(pos['x'], pos['y'], geometry['bounds'], geometry['map_name'])
            item['origin_px'] = (inverse_points([p], config['minimap'])[0]-[x, y]).tolist()
        else:
            item['diagnostics'].append('missing_origin')
        segment = next(((i, s) for i, s in enumerate(segments) if s.kind == 'live'
                        and s.action_start_ms <= cast['cast_action_ms'] < s.action_end_ms), None)
        if not segment:
            item['diagnostics'].append('missing_alignment' if not segments else 'outside_video')
        else:
            sid, seg = segment
            rate = (seg.video_end_ms-seg.video_start_ms)/(seg.action_end_ms-seg.action_start_ms)
            at = seg.video_start_ms+(cast['cast_action_ms']-seg.action_start_ms)*rate
            error = seg.error_ms*rate
            lo, hi = at-error, at+error
            item.update(segment_id=sid, cast_video_ms=at, launch_window_ms=[lo, hi],
                start_ms=max(seg.video_start_ms, lo-PARAMS['before_ms']),
                initial_end_ms=min(seg.video_end_ms, hi+PARAMS['after_ms']),
                hard_end_ms=min(seg.video_end_ms, hi+PARAMS['extension_ms']))
            item['deadline_ms'] = item['initial_end_ms']
        result.append(item)
    return result


def search_windows(items):
    merged = []
    for r in sorted((r for r in items if 'segment_id' in r), key=lambda r: (r['segment_id'], r['start_ms'])):
        a, b, sid = r['start_ms'], r['hard_end_ms'], r['segment_id']
        if merged and merged[-1]['segment_id'] == sid and a <= merged[-1]['end_ms']:
            merged[-1]['end_ms'] = max(b, merged[-1]['end_ms'])
            merged[-1]['cast_ids'].append(r['cast_id'])
        else:
            merged.append(dict(segment_id=sid, start_ms=a, end_ms=b, cast_ids=[r['cast_id']]))
    return merged


def distance(a, b):
    return math.hypot(a['x']-b['x'], a['y']-b['y'])


def motion_fit(samples):
    """Robust time-domain velocity; pairwise slopes resist boundary jitter."""
    times = np.array([p['video_ms'] for p in samples], dtype=float)/1000
    xy = np.array([[p['x'], p['y']] for p in samples], dtype=float)
    if len(times) < 3 or times[-1] <= times[0]:
        return None
    slopes = [(xy[j]-xy[i])/(times[j]-times[i]) for i in range(len(times))
              for j in range(i+1, len(times)) if times[j]-times[i] >= min(.05, (times[-1]-times[0])/2)]
    if not slopes:
        return None
    velocity = np.median(slopes, axis=0)
    intercept = np.median(xy-(times-times[0])[:,None]*velocity, axis=0)
    residual = float(np.median(np.linalg.norm(xy-(intercept+(times-times[0])[:,None]*velocity), axis=1)))
    return velocity, intercept, residual


def gap_quality(track, frame_ms):
    missing = [max(0, round((b-a)/frame_ms)-1) for a,b in track['gaps']]
    fraction = sum(missing)/max(1, len(track['samples'])+sum(missing))
    short = all(n <= PARAMS['max_short_missing_frames'] for n in missing) and fraction <= PARAMS['max_missing_fraction']
    return short, missing, fraction


class NativeTracker:
    def __init__(self, frame_ms):
        self.frame_ms = frame_ms
        self.active = []
        self.finished = []

    def update(self, pts, hits, live=True):
        if not live:
            for t in self.active:
                t['end_reason'] = 'not_live'
            self.finished.extend(self.active); self.active = []
            return
        alive = []
        for t in self.active:
            if pts-t['samples'][-1]['video_ms'] <= PARAMS['recovery_ms']:
                alive.append(t)
            else:
                t['end_reason'] = 'detection_gap'
                self.finished.append(t)
        self.active = alive
        edges = []
        for i, t in enumerate(self.active):
            last = t['samples'][-1]; dt = pts-last['video_ms']
            for j, h in enumerate(hits):
                if dt > 0 and h['colour'] == last['colour'] and distance(last, h) <= PARAMS['max_speed_px_s']*dt/1000+2:
                    # Reject sharp deviations from locally observed movement;
                    # no same-map historical speed enters this prediction.
                    if len(t['samples']) >= 3:
                        first = t['samples'][max(0, len(t['samples'])-5)]
                        elapsed = last['video_ms']-first['video_ms']
                        if elapsed > 0:
                            predicted = {k: last[k]+(last[k]-first[k])*dt/elapsed for k in ('x', 'y')}
                            if distance(predicted, h) > max(4, PARAMS['max_speed_px_s']*dt/1000+2):
                                continue
                            if dt > PARAMS['max_gap_ms']:
                                velocity = np.array([last[k]-first[k] for k in ('x','y')])/elapsed
                                step = np.array([h[k]-last[k] for k in ('x','y')])
                                if (np.linalg.norm(velocity) < .02 or step @ velocity < 0 or
                                        distance(predicted,h) > max(4, .25*PARAMS['max_speed_px_s']*dt/1000+2)):
                                    continue
                    elif dt > PARAMS['max_gap_ms']:
                        continue
                    edges.append((i, j))
        continued, consumed = [], set()
        for i, t in enumerate(self.active):
            options = [j for ci, j in edges if ci == i]
            if t.get('confirmed') and len(options) > 1:
                strong = [j for j in options if hits[j]['score'] >= PARAMS['strong_score']]
                if len(strong)==1:
                    options=strong  # unconfirmed weak noise cannot fork an established path
            competitors = lambda j: sum(cj==j and (self.active[ci].get('confirmed') or not t.get('confirmed')) for ci,cj in edges)
            if len(options) == 1 and competitors(options[0]) == 1 and options[0] not in consumed:
                j = options[0]; consumed.add(j)
                dt = pts-t['samples'][-1]['video_ms']
                if dt > self.frame_ms*1.6:
                    t['gaps'].append([t['samples'][-1]['video_ms'], pts])
                if dt > PARAMS['max_gap_ms']:
                    t['recovery_pending'] = 3
                    t.setdefault('recoveries', []).append([t['samples'][-1]['video_ms'],pts])
                if t.get('recovery_pending'):
                    t['recovery_pending'] -= 1
                t['fork_count'] = 0
                t['samples'].append({**hits[j], 'video_ms': pts})
                movement = distance(t['samples'][0], t['samples'][-1])
                consecutive = all(b['video_ms']-a['video_ms'] <= self.frame_ms*1.6 for a,b in zip(t['samples'][-3:],t['samples'][-2:]))
                strong_start = t['samples'][0]['score'] >= PARAMS['strong_score']
                strong_seen = any(p['score'] >= PARAMS['strong_score'] for p in t['samples'])
                t['confirmed'] = t.get('confirmed',False) or bool(len(t['samples'])>=3 and consecutive and strong_seen and (strong_start or movement>=8))
                if not t.get('recovery_pending'):
                    self._stop(t)
                if t.get('stop'):
                    t['end_reason'] = 'observed_stop' if movement >= 8 else 'stationary_candidate'
                    self.finished.append(t)
                else:
                    continued.append(t)
            elif options:
                t['fork_count'] = t.get('fork_count',0)+1
                if t['fork_count'] >= 3:
                    t['end_reason'] = 'ambiguous_branch'; t['ambiguous'] = True
                    self.finished.append(t)
                else:
                    continued.append(t)
                consumed.update(options)  # do not restart a competing branch as clean evidence
            else:
                continued.append(t)
        for j, hit in enumerate(hits):
            if j not in consumed and hit.get('root_cast_ids'):
                continued.append({'samples': [{**hit, 'video_ms': pts}],
                    'root_cast_ids': sorted(hit['root_cast_ids']), 'gaps': [], 'ambiguous': False,
                    'confirmed':False, 'recoveries':[], 'recovery_pending':0})
        self.active = sorted(continued,key=lambda t:not t.get('confirmed',False))

    def _stop(self, track):
        samples = track['samples']
        if len(samples) < 3:
            return
        earliest = samples[-1]['video_ms']-PARAMS['stop_ms']
        before = [i for i, p in enumerate(samples) if p['video_ms'] <= earliest]
        if not before:
            return
        i = before[-1]; window = samples[i:]
        xy = np.array([[p['x'], p['y']] for p in window]); center = np.median(xy, axis=0)
        if np.max(np.linalg.norm(xy-center, axis=1)) <= PARAMS['stop_radius_px']:
            track['stop'] = {'center_px': center.tolist(),
                'video_window_ms': [samples[max(0, i-1)]['video_ms'], samples[i]['video_ms']],
                'support_end_ms': samples[-1]['video_ms']}

    def close(self):
        for t in self.active:
            t['end_reason'] = 'window_truncated'
        self.finished.extend(self.active); self.active = []
        return [t for t in self.finished if len(t['samples']) >= 3]


def local_candidates(roi, template, roots, tracks, pts=None, detector=None):
    boxes = []
    for r in roots:
        if r['origin_px'] is not None:
            boxes.append((*r['origin_px'], PARAMS['origin_radius']+14))
    for t in tracks:
        p = t['samples'][-1]
        dt = max(0, (pts-p['video_ms']) if pts is not None else 0)
        boxes.append((p['x'], p['y'], max(36, PARAMS['max_speed_px_s']*dt/1000+16)))
    found = []
    used = set()
    for cx, cy, radius in boxes:
        a, b = max(0, int(cx-radius)), max(0, int(cy-radius))
        c, d = min(roi.shape[1], int(cx+radius+1)), min(roi.shape[0], int(cy+radius+1))
        if min(c-a, d-b) < template.shape[0] or (a,b,c,d) in used:
            continue
        used.add((a,b,c,d))
        for h in candidates(roi[b:d, a:c], template, PARAMS['weak_score'], detector=detector):
            h = {**h, 'x': h['x']+a, 'y': h['y']+b}
            h['root_cast_ids'] = [r['cast_id'] for r in roots if r['origin_px'] is not None
                and math.dist(r['origin_px'], [h['x'], h['y']]) <= PARAMS['origin_radius']]
            found.append(h)
    kept = []
    for h in sorted(found, key=lambda h: (-h['score'], h['x'], h['y'])):
        existing = next((k for k in kept if k['colour'] == h['colour'] and distance(k, h) <= 3), None)
        if existing:
            existing['root_cast_ids'] = sorted(set(existing['root_cast_ids']) | set(h['root_cast_ids']))
        else:
            kept.append(h)
    return kept


def fallback_colour(frame, req, ctx, config, action, pts):
    if req['colour_vote_last_ms'] is not None and pts-req['colour_vote_last_ms'] < 100:
        return
    pid = req['player_id']
    states = [p for p in ctx['positions'] if p['player_id'] == pid and
              p['action_ms'] <= action < p['valid_until_ms'] and action-p['action_ms'] <= 1000]
    if not states:
        return
    p = max(states, key=lambda p: p['action_ms'])
    plot = rib_to_plot(p['x'], p['y'], ctx['geometry']['bounds'], ctx['geometry']['map_name'])
    cx, cy = map(lambda v: int(round(v)), inverse_points([plot], config['minimap'])[0])
    if min(cx, cy) < 16 or cx+17 > frame.shape[1] or cy+17 > frame.shape[0]:
        return
    counts = sorted(((int(mask.sum()), colour) for colour, mask in colour_masks(frame[cy-16:cy+17, cx-16:cx+17]).items()), reverse=True)
    if counts[0][0] >= 20 and counts[0][0] > 3*max(1, counts[1][0]):
        req['colour_votes'].append({'video_ms': pts, 'colour': counts[0][1]})
        req['colour_vote_last_ms'] = pts


def cast_edges(track, items, palette):
    rows = track['samples']; first = rows[0]
    xy = np.array([[p['x'], p['y']] for p in rows])
    prefix = [p for p in rows if p['video_ms'] <= first['video_ms']+PARAMS['direction_window_ms']]
    # Exclude a settled tail from the initial velocity fit of short flights.
    if track.get('stop'):
        moving = [p for p in prefix if p['video_ms'] <= track['stop']['video_window_ms'][1]]
        if len(moving)>=3: prefix=moving
    fit = motion_fit(prefix)
    velocity = fit[0] if fit else np.zeros(2)
    local_speed = float(np.linalg.norm(velocity))
    direction = velocity/max(local_speed,1e-9)
    moving_length = math.dist([prefix[0]['x'],prefix[0]['y']],[prefix[-1]['x'],prefix[-1]['y']]) if prefix else 0
    stop = track.get('stop'); end = stop['center_px'] if stop else track.get('body_center_px')
    if end is None:
        return []
    if track.get('recovery_pending') or track.get('end_reason') in ('ambiguous_branch','not_live'):
        return []
    displacement = math.dist(xy[0], end)
    if displacement < 8 and (not track.get('body_confirmation') or track['body_confirmation'].get('preceding_absence_ms') is None):
        return []
    intervals = [b['video_ms']-a['video_ms'] for a,b in zip(rows,rows[1:])]
    frame_ms = track.get('frame_ms',float(np.median(intervals)) if intervals else 1000/60)
    short_gaps, missing_frames, missing_fraction = gap_quality(track, frame_ms)
    result = []
    for r in items:
        if r['cast_id'] not in track['root_cast_ids'] or r['origin_px'] is None:
            continue
        origin = np.array(r['origin_px']); gap = float(np.linalg.norm(origin-xy[0]))
        colour = palette.get(r['team'])
        colour_source = 'round_calibration' if colour else 'unknown'
        votes = Counter(p['colour'] for p in r['colour_votes'])
        if not colour and sum(votes.values()) >= 3:
            best, count = votes.most_common(1)[0]
            if count/sum(votes.values()) >= .85:
                colour, colour_source = best, 'cast_player_votes'
        if colour and first['colour'] != colour:
            continue
        lo, hi = r['launch_window_ms']
        direct = gap <= PARAMS['direct_radius']
        along = float((origin-xy[0]) @ direction)
        lateral = float(abs((origin-xy[0])[0]*direction[1]-(origin-xy[0])[1]*direction[0]))
        departure = first['video_ms']
        if not direct:
            if moving_length < 8 or along > 0 or lateral > PARAMS['corridor_px'] or not 20 <= local_speed <= 200:
                continue
            departure += along/local_speed*1000
        if not lo-250 <= departure <= hi+250:
            continue
        complete = bool(direct and stop and displacement >= 8 and not track['gaps'] and not track['ambiguous'])
        strong = any(p['score'] >= PARAMS['strong_score'] for p in rows)
        if not strong and displacement < 2:
            continue  # a stationary weak match has no corroborating motion
        supported = bool(stop and displacement>=8 and colour and strong and fit and fit[2]<=3
                         and short_gaps and not track['ambiguous'] and not track.get('recoveries'))
        confidence = 'supported' if supported else 'low'
        score = (100000 if supported else 10000) + (1000 if complete else 0) + (100 if strong else 0)
        score += 10/(1+gap) + 1/(1+abs(departure-(lo+hi)/2)/1000) + np.median([p['score'] for p in rows])*.01
        result.append({'cast_id': r['cast_id'], 'basis': 'flight_path' if complete else 'flight_partial',
            'confidence': confidence, 'score': float(score), 'source_distance_px': gap,
            'source_lateral_px': lateral, 'departure_video_ms': departure,
            'colour_source': colour_source, 'weak_only': not strong,
            'observed_stop': bool(stop), 'source_occluded': not direct,
            'near_origin_occlusion': not direct and gap<=PARAMS['occluded_origin_radius'],
            'motion_residual_px': fit[2] if fit else None, 'missing_fraction':missing_fraction,
            'missing_frames':missing_frames, 'recovered':bool(track.get('recoveries')),
            'reason_codes': (['origin_occluded'] if not direct else []) +
                (['short_detection_gap'] if track['gaps'] and short_gaps else ['long_detection_gap'] if track['gaps'] else []) +
                (['recovered_connection'] if track.get('recoveries') else []) +
                (['stationary_candidate'] if displacement<8 else []) +
                ([] if colour else ['unknown_colour']) + ([] if strong else ['weak_only'])})
    # The same fragment without a plateau cannot establish an endpoint when
    # more than one cast remains possible, even if a body was seen nearby.
    return result if stop or len(result) == 1 else []


def input_signature(payload, config, root=store.ROOT):
    from . import omen_colours
    source = store.asset_path(config['video']['asset_id'], root)
    catalog, _ = load_replay(payload['map_id'])
    calibration = omen_colours.current(payload,config,root)
    return store.digest({'version': VERSION, 'params': PARAMS, 'source': _signature(source),
        'detector': detector_fingerprint(config.get('smoke_detector')),
        'rib': _signature(REPO/'exports/vct_2026'/catalog['rel_path']), 'calibration': calibration,
        'minimap': config['minimap'], 'video': config['video'], 'round': payload['round_num'],
        'alignment': payload.get('alignment', []), 'geometry': payload['geometry'], 'casts': payload['casts'],
        'code': {n: Path(__file__).with_name(n).read_text(encoding='utf-8') for n in
                 ('omen_cast_tracks.py', 'omen_flight.py', 'smoke_centers.py', 'pipeline.py', 'media.py', 'skill_events.py')}})


def current(payload, config, root=store.ROOT):
    path = store.round_dir(payload['map_id'], payload['round_num'], root)/'omen-cast-tracks.json'
    if not path.exists():
        return {'status': 'not_processed', 'tracks': [], 'casts': []}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('fingerprint') != input_signature(payload, config, root):
        return {'status': 'stale', 'tracks': [], 'casts': []}
    return data


def process_round(mid, number, root=store.ROOT):
    from . import omen_colours
    if mid not in MAPS:
        raise ValueError('Holdout excluded')
    started = time.monotonic()
    config = json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
    base, history = store.load(mid, number, root)
    payload = context(mid, number) | (base or {}) | {'revision': len(history)}
    calibration = omen_colours.process(payload,config,root)
    signature = input_signature(payload, config, root)
    cached = cache_root(root)/'omen-cast-tracks'/f'{mid}-r{number:03d}-{signature}.json'
    if cached.exists():
        result = json.loads(cached.read_text(encoding='utf-8'))
        store.atomic_json(store.round_dir(mid, number, root)/'omen-cast-tracks.json', result)
        return {'map_id': mid, 'round_num': number, **result['counts'], 'cached': True}
    casts = [c for c in _round_events(mid, number, config, alignment=payload['alignment']) if c['ability_id']=='dark-cover']
    items = requests(casts, config, payload['alignment'], payload['geometry'])
    teams = {p['player_id']: p['team'] for p in payload['players']}
    for r in items:
        r['team'] = teams[r['player_id']]
    directory = store.round_dir(mid, number, root)
    palette = calibration.get('team_to_colour', {}) if calibration.get('status')=='calibrated' else {}
    windows = search_windows(items)
    tracker = NativeTracker(1000/config['video']['fps'])
    decoded, measured, live_frames = 0, 0, 0
    segs = segments_from(payload['alignment'])
    x, y, w, h = config['minimap']['rect']
    rnd = next(r for r in config['rounds'] if r['round_num']==number)
    source = store.asset_path(config['video']['asset_id'], root)
    template = load_template(root) if windows else None
    static = overview_edges(payload['geometry']['map_name'], config['minimap'], REPO) if windows else None
    for window in windows:
        active_items = [r for r in items if r['cast_id'] in window['cast_ids']]
        for pts, frame in frames(source, window['start_ms'], window['end_ms'], None):
            decoded += 1
            for r in active_items:
                if pts >= r['deadline_ms']-tracker.frame_ms and any(r['cast_id'] in t['root_cast_ids'] and len(t['samples']) >= 3 for t in tracker.active):
                    r['deadline_ms'] = r['hard_end_ms']
            pending = [t for t in tracker.finished if len(t['samples']) >= 3 and
                not t.get('body_confirmation') and 0 <= pts-t['samples'][-1]['video_ms'] <= PARAMS['body_after_ms']]
            roots = [r for r in active_items if r['start_ms'] <= pts < r['deadline_ms']]
            if not roots and not tracker.active and not pending:
                if all(pts >= r['deadline_ms'] for r in active_items):
                    break
                continue
            mapped = map_time(segs, pts)
            live = mapped is not None and round_header_visible(frame, rnd)
            if not live:
                tracker.update(pts, [], False)
                continue
            live_frames += 1
            roi = frame[y:y+h, x:x+w]
            for r in roots:
                r['live_frames'] += 1
                if not palette.get(r['team']):
                    fallback_colour(frame, r, payload, config, mapped[0], pts)
            hits = local_candidates(roi, template, roots, tracker.active, pts, config.get('smoke_detector'))
            measured += 1
            tracker.update(pts, hits)
            # Body checks are native and local. Require a previous readable
            # absence for a no-stop endpoint, rather than adopting an old smoke.
            for t in [*tracker.active, *pending]:
                p = t['samples'][-1]; center = t.get('stop', {}).get('center_px', [p['x'], p['y']])
                if pts-t.get('last_body_check', -1e10) < 50:
                    continue
                t['last_body_check'] = pts
                checks = measure(roi, [(center[0], center[1], radius) for radius in range(9,18)], static)
                if not checks:
                    t['body_absent_at'] = pts
                    t['body_absent_center'] = center
                elif t.get('stop') or ('body_absent_at' in t and 0 < pts-t['body_absent_at'] <= 100
                                         and math.dist(center,t['body_absent_center']) <= 3):
                    t['body_confirmation'] = {'video_ms': pts, 'preceding_absence_ms': t.get('body_absent_at')}
                    t['body_center_px'] = center
        tracker.close()
    raw_tracks = tracker.close()
    tracks = []
    for t in raw_tracks:
        t['frame_ms'] = tracker.frame_ms
        edges = cast_edges(t, items, palette)
        first, last = t['samples'][0], t['samples'][-1]
        tid = 'omen-cast-track-'+store.digest([mid, number, first['video_ms'], first['x'], first['y'], first['colour']])[:24]
        center = t.get('stop', {}).get('center_px', t.get('body_center_px'))
        point = project([[center[0]+x, center[1]+y]], config['minimap']['homography'])[0] if center else None
        arrival = None
        if center:
            bound = t['stop']['video_window_ms'] if t.get('stop') else [t['body_confirmation']['preceding_absence_ms'], t['body_confirmation']['video_ms']]
            times = [map_time(segs, v) for v in bound]
            if all(times):
                arrival = {'semantics': 'observed_marker_arrival_not_activation', 'video_window_ms': bound,
                    'action_window_ms': [times[0][0]-times[0][1], times[1][0]+times[1][1]]}
        selected = np.linspace(0, len(t['samples'])-1, min(12, len(t['samples'])), dtype=int)
        evidence = [{'asset_id': config['video']['asset_id'], 'video_ms': t['samples'][i]['video_ms'],
                     'frame_ms': tracker.frame_ms, 'crop': [x,y,w,h]} for i in selected]
        tracks.append({'id': tid, 'center_plot_percent': point, 'center_native_px': center,
            'samples': t['samples'], 'root_cast_ids': t['root_cast_ids'], 'edges': edges,
            'gaps': t['gaps'], 'end_reason': t['end_reason'], 'ambiguous': t['ambiguous'],
            'recoveries':t.get('recoveries',[]), 'confirmed':t.get('confirmed',False),
            'stop':t.get('stop'), 'frame_ms':tracker.frame_ms,
            'arrival_observation': arrival, 'body_confirmation': t.get('body_confirmation'), 'evidence': evidence})
    diagnostics = []
    for r in items:
        related = [t for t in tracks if r['cast_id'] in t['root_cast_ids']]
        reasons = list(r['diagnostics'])
        if not reasons and not r['live_frames']:
            reasons.append('not_live')
        elif not related and not reasons:
            reasons.append('no_departure_seen')
        elif related and not any(any(e['cast_id']==r['cast_id'] for e in t['edges']) for t in related):
            reasons.append('no_stop_seen' if not any(t['arrival_observation'] for t in related) else 'incompatible_departure')
        if any(t['end_reason']=='window_truncated' for t in related):
            reasons.append('window_truncated')
        if any(t['ambiguous'] for t in related):
            reasons.append('ambiguous_branch')
        if any(t['end_reason']=='stationary_candidate' for t in related):
            reasons.append('stationary_candidate')
        if any(t.get('recoveries') for t in related):
            reasons.append('recovered_connection')
        diagnostics.append({'cast_id': r['cast_id'], 'origin_native_px': r['origin_px'],
            'cast_video_ms': r['cast_video_ms'], 'reasons': reasons,
            'track_ids': [t['id'] for t in related], 'live_frames': r['live_frames'],
            'colour_votes': r['colour_votes'], 'search_window_ms': [r.get('start_ms'), r.get('deadline_ms')]})
    counts = {'casts': len(items), 'track_fragments': len(tracks),
        'casts_with_edges': len({e['cast_id'] for t in tracks for e in t['edges']}),
        'complete_candidates': len({e['cast_id'] for t in tracks for e in t['edges'] if e['basis']=='flight_path'}),
        'decoded_frames': decoded, 'detection_frames': measured, 'live_frames': live_frames,
        'elapsed_seconds': round(time.monotonic()-started, 3)}
    result = {'version': VERSION, 'status': 'available', 'fingerprint': signature,
        'alignment_digest': store.digest(payload['alignment']), 'coordinate_digest': store.digest(config['minimap']),
        'map_id': mid, 'round_num': number, 'parameters': PARAMS,
        'detector': detector_configuration(config.get('smoke_detector')),
        'tracks': tracks, 'casts': diagnostics, 'counts': counts, 'historical_timing_used': False}
    store.atomic_json(cached, result)
    store.atomic_json(directory/'omen-cast-tracks.json', result)
    return {'map_id': mid, 'round_num': number, **counts, 'cached': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--maps', nargs='+', default=list(MAPS))
    parser.add_argument('--rounds', type=int, nargs='+')
    parser.add_argument('--workers', type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    if set(args.maps)-set(MAPS):
        parser.error('Holdout excluded')
    cv2.setNumThreads(2)
    batch_started=time.monotonic()
    batch_rows=[]
    for mid in args.maps:
        cfg = json.loads((store.ROOT/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        numbers = [r['round_num'] for r in cfg['rounds'] if not args.rounds or r['round_num'] in args.rounds]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(lambda n: process_round(mid, n), numbers):
                batch_rows.append(result)
                print(json.dumps(result), flush=True)
    store.atomic_json(store.ROOT/'reports/omen-cast-processing-run.json',{
        'version':VERSION,'maps':args.maps,'rounds':args.rounds,'workers':args.workers,
        'wall_seconds':round(time.monotonic()-batch_started,3),'rows':batch_rows})
