"""Track native Omen minimap animation, independently of stationary smoke ROIs.

The sampled points are broadcast icon centres, not physical 3D projectiles.
An occluded origin is tested against a short backwards path corridor; it is
never inserted into the observed path. Arrival is not an activation boundary.
Calibration is restricted to the first development match, never the holdout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.team_analysis.minimap import rib_to_plot
from .alignment import map_time, segments_from, refinement_windows
from .attribution_features import colour_masks, colour_votes, inverse_points, resolve_colours
from .media import frames
from .pipeline import round_header_visible
from .replay import REPO, context, load_replay
from .schema import AbilityVisualSpatial
from .storage import cache_root
from .store import ROOT, asset_path, atomic_json, digest, locked, round_dir
from .vision import project

VERSION = 'omen-minimap-flight-4'
DEVELOPMENT_MAPS = {'270-m1', '270-m2', '274-m1', '274-m2'}
TEMPLATE = {'map_id': '270-m1', 'round_num': 2, 'cast_id': '270-m1-r2-e681',
            'video_ms': 143810.33333333334, 'centre_in_crop': [321, 119],
            'half_size': 13, 'colour': 'red', 'min_score': .61}


def _signature(path):
    path = Path(path)
    stat = path.stat()
    return {'path': str(path.resolve()), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def fingerprint(map_id, config, base, root=ROOT):
    row, _ = load_replay(map_id)
    template_config = json.loads((root / 'configs' / f'{TEMPLATE["map_id"]}.json').read_text(encoding='utf-8'))
    names = ('omen_flight.py', 'alignment.py', 'attribution_features.py', 'media.py',
             'pipeline.py', 'rings.py', 'vision.py', 'replay.py', 'skill_events.py', 'smoke_layout.py')
    return digest({'version': VERSION, 'template': TEMPLATE, 'config': config,
        'source': _signature(asset_path(config['video']['asset_id'], root)),
        'template_source': _signature(asset_path(template_config['video']['asset_id'], root)),
        'template_minimap': template_config['minimap'], 'alignment': base['alignment'],
        'coordinates': base['coordinate_version'],
        'rib': _signature(REPO / 'exports/vct_2026' / row['rel_path']),
        'code': {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names}})


def load_template(root=ROOT):
    config = json.loads((root / 'configs' / f'{TEMPLATE["map_id"]}.json').read_text(encoding='utf-8'))
    pts, frame = next(frames(asset_path(config['video']['asset_id'], root),
                             TEMPLATE['video_ms']-.001, TEMPLATE['video_ms']+40, None))
    if abs(pts-TEMPLATE['video_ms']) > .01:
        raise ValueError('Native template PTS changed')
    x, y, _, _ = config['minimap']['rect']
    cx, cy = TEMPLATE['centre_in_crop']; half = TEMPLATE['half_size']
    patch = frame[y+cy-half:y+cy+half+1, x+cx-half:x+cx+half+1]
    mask = colour_masks(patch)[TEMPLATE['colour']].astype(np.float32)
    if mask.sum() < 30:
        raise ValueError('Native Omen ring template is unreadable')
    return mask


# Experimental branch remains opt-in until frozen detector acceptance passes.
DETECTOR_VERSION = 'omen-ring-low-saturation-1'
TEAL_SATURATION_MIN = None


def _mask_candidates(mask, value, template, min_score, colour, branch, saturation_min):
    half = template.shape[0]//2
    if min(mask.shape) < template.shape[0]:
        return []
    yy, xx = np.ogrid[-half:half+1, -half:half+1]
    squared = xx*xx+yy*yy
    ring = (squared >= 16) & (squared < 64)
    halo = (squared >= 81) & (squared < 144)
    scores = cv2.matchTemplate(mask.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
    result = []
    for _ in range(20):
        _, score, _, xy = cv2.minMaxLoc(scores)
        if score < min_score:
            break
        x, y = xy
        scores[max(0,y-half):y+half+1, max(0,x-half):x+half+1] = -1
        patch = value[y:y+2*half+1, x:x+2*half+1]
        contrast = float(np.median(patch[ring])-np.median(patch[halo]))
        halo_dark = float((patch[halo] < 120).mean())
        if contrast < 18 or halo_dark < .55:
            continue
        result.append({'x': float(x+half), 'y': float(y+half), 'colour': colour,
                       'score': float(score), 'halo_contrast': contrast,
                       'detector_branch': branch, 'saturation_min': saturation_min,
                       'score_threshold': min_score, 'halo_dark': halo_dark})
    return result


def candidates(roi, template, min_score=.61, *, teal_saturation_min=TEAL_SATURATION_MIN):
    """Independent original/low-saturation passes; original peaks cannot be displaced.

    ``None`` explicitly evaluates the original detector. Additional candidates
    remain visual observations, with no ownership or lifecycle implication.
    """
    if teal_saturation_min not in (None, 30, 40, 50):
        raise ValueError('teal_saturation_min must be None, 30, 40 or 50')
    masks = colour_masks(roi)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    result = []
    for colour, mask in masks.items():
        result.extend(_mask_candidates(mask, value, template, min_score, colour,
                                       'original', 65 if colour == 'teal' else 120))
    if teal_saturation_min is not None:
        h, s, v = cv2.split(hsv)
        mask = (h >= 72) & (h <= 100) & (s >= teal_saturation_min) & (v >= 85)
        extra = _mask_candidates(mask, value, template, min_score, 'teal',
                                 'low_saturation', teal_saturation_min)
        for hit in sorted(extra, key=lambda r: (-r['score'], r['x'], r['y'])):
            if not any(r['colour'] == 'teal' and
                       math.hypot(r['x']-hit['x'], r['y']-hit['y']) <= 3 for r in result):
                result.append(hit)
    return result


def track(observations, *, max_gap_ms, max_speed_px_s=200):
    """One-to-one edges only; an unreadable frame explicitly breaks continuity."""
    tracks, active = [], []
    for observation in observations:
        if not observation.get('live', True):
            active = []
            continue
        pts = observation['video_ms']; current = observation['candidates']
        active = [i for i in active if 0 < pts-tracks[i][-1]['video_ms'] <= max_gap_ms
                  and tracks[i][-1].get('segment_id') == observation.get('segment_id')]
        edges = [(ci, ti) for ci, c in enumerate(current) for ti in active
                 if c['colour'] == tracks[ti][-1]['colour'] and
                 math.hypot(c['x']-tracks[ti][-1]['x'], c['y']-tracks[ti][-1]['y']) <=
                 max_speed_px_s*(pts-tracks[ti][-1]['video_ms'])/1000+2]
        next_active = []
        # Missing/rejected detections break the path too. Sampling at native
        # rate during refinement means we do not silently fill an occlusion.
        for ci, c in enumerate(current):
            compatible = [ti for cj, ti in edges if cj == ci]
            unique = len(compatible) == 1 and sum(ti == compatible[0] for _, ti in edges) == 1
            row = {**c, 'video_ms': pts, 'segment_id': observation.get('segment_id')}
            if unique:
                ti = compatible[0]; tracks[ti].append(row)
            else:
                ti = len(tracks); tracks.append([row])
            next_active.append(ti)
        active = next_active
    return [t for t in tracks if len(t) >= 3 and t[-1]['video_ms']-t[0]['video_ms'] >= 200
            and max(math.hypot(p['x']-t[0]['x'], p['y']-t[0]['y']) for p in t) >= 8]


def motion_summary(rows):
    """Record a sustained stop; never call the last detection a landing."""
    pts = np.asarray([p['video_ms'] for p in rows])
    xy = np.asarray([[p['x'], p['y']] for p in rows])
    stop = None
    for i in range(1, len(rows)):
        end = int(np.searchsorted(pts, pts[i]+300))
        if end >= len(rows):
            break
        window = xy[i:end+1]
        centre = np.median(window, axis=0)
        if np.max(np.linalg.norm(window-centre, axis=1)) <= 2 and np.linalg.norm(centre-xy[0]) >= 8:
            stop = {'video_window_ms': [float(pts[i-1]), float(pts[i])],
                    'point_px': centre.tolist(), 'stationary_support_end_ms': float(pts[end])}
            break
    end_index = int(np.searchsorted(pts, stop['video_window_ms'][0])) if stop else len(rows)-1
    # A stable icon can take several frames to settle after actual movement.
    # Fit a moving prefix followed by a plateau, rather than treating all
    # pre-settlement jitter as projectile travel. This is a marker measurement,
    # never the physical speed used by the mechanism timing model.
    if stop and end_index >= 3:
        support = int(np.searchsorted(pts, stop['stationary_support_end_ms'])) + 1
        elapsed_all = (pts[:support] - pts[0]) / 1000
        fits = []
        for boundary in range(2, end_index + 1):
            design = np.column_stack((np.minimum(elapsed_all, elapsed_all[boundary]),
                                      np.ones(support)))
            fitted = design @ np.linalg.lstsq(design, xy[:support], rcond=None)[0]
            fits.append((float(np.sum((fitted - xy[:support]) ** 2)), boundary))
        _, end_index = min(fits)
        # Detect sustained departure from the moving-prefix line before fitting
        # the final speed. The plateau centre can itself drift by a few pixels,
        # so forcing a continuous line through that centre biases the break late.
        first_bad = None
        for i in range(3, end_index + 1):
            elapsed_prefix = (pts[:i] - pts[0]) / 1000
            fit = np.linalg.lstsq(np.column_stack((elapsed_prefix, np.ones(i))), xy[:i], rcond=None)[0]
            predicted = fit[0] * ((pts[i] - pts[0]) / 1000) + fit[1]
            deviation = float(np.linalg.norm(predicted - xy[i]))
            if deviation > 2 and np.linalg.norm(xy[i-1] - xy[0]) >= 8:
                if first_bad is not None:
                    end_index = first_bad - 1
                    break
                first_bad = i
            else:
                first_bad = None
        stop['settled_video_window_ms'] = list(stop['video_window_ms'])
        # Retain the entire movement-to-settlement range as uncertainty.
        stop['video_window_ms'][0] = float(pts[max(0, end_index - 1)])
    moving = xy[:max(3, end_index+1)]
    delta = moving[-1]-moving[0]
    length = float(np.linalg.norm(delta))
    direction = delta/max(length, 1e-9)
    residuals = moving-moving[0]
    residual = float(np.max(np.abs(residuals[:, 0]*direction[1]-residuals[:, 1]*direction[0])))
    elapsed = (pts[:len(moving)]-pts[0])/1000
    design = np.column_stack((elapsed, np.ones(len(elapsed))))
    fit = np.linalg.lstsq(design, moving, rcond=None)[0]
    velocities = fit[0]
    speed = float(np.linalg.norm(velocities))
    time_residual = float(np.max(np.linalg.norm(design @ fit-moving, axis=1)))
    gaps = np.diff(pts[:len(moving)])
    step_error = np.linalg.norm(np.diff(moving, axis=0)-gaps[:, None]/1000*velocities, axis=1)
    return {'arrival': stop, 'first_point_px': xy[0].tolist(), 'direction': direction.tolist(),
            'observed_displacement_px': length, 'line_residual_px': residual,
            'observed_speed_px_s': speed,
            'time_fit_residual_px': time_residual,
            'max_step_error_px': float(np.max(step_error)),
            'monotonic_pts': bool(np.all(gaps > 0)),
            'max_observation_gap_ms': float(np.max(gaps)),
            'moving_sample_count': len(moving),
            'motion_method': 'moving_prefix_stationary_plateau',
            'source_is_directly_observed': False}


def associate(rows, summary, casts, calibration, origins):
    """Require colour, source corridor and a compatible launch-time interval.

    The source corridor is an inferred short missing origin, not a new visual
    sample. Multiple compatible casts survive even if one is closer in time.
    """
    palette = calibration.get('team_to_colour', {}) if calibration.get('status') == 'calibrated' else {}
    first = np.asarray(summary['first_point_px']); direction = np.asarray(summary['direction'])
    speed = summary.get('observed_speed_px_s')
    # Fast native markers are valid when observed positions fit their PTS.
    # A straight line alone is insufficient: reject teleports and timing jumps.
    usable_motion = (summary['observed_displacement_px'] >= 12 and summary['line_residual_px'] <= 5
                     and speed is not None and speed >= 20
                     and summary.get('monotonic_pts', False)
                     and summary.get('max_observation_gap_ms', math.inf) <= 500
                     and summary.get('time_fit_residual_px', math.inf) <= 5
                     and summary.get('max_step_error_px', math.inf) <= 8)
    retained, diagnostics = [], []
    for cast in casts:
        if cast['ability_id'] != 'dark-cover' or cast.get('agent') != 'omen':
            continue
        origin = origins.get(cast['cast_id'])
        known = origin is not None
        reasons = []
        lateral = along = launch_video_ms = launch_error_ms = None
        if palette and origin and palette.get(origin['team']) != rows[0]['colour']:
            reasons.append('Calibrated opposing team colour')
        if rows[0].get('action_ms') is not None and rows[0].get('alignment_error_ms') is not None:
            observed = rows[0]['action_ms']; error = rows[0]['alignment_error_ms']
            if cast['cast_action_ms'] > observed+error+250:
                reasons.append('RIB cast is later than the observed departure including clock uncertainty')
        if origin is not None:
            delta = np.asarray(origin['point_px'])-first
            along = float(delta @ direction)
            lateral = float(abs(delta[0]*direction[1]-delta[1]*direction[0]))
            if usable_motion and (lateral > 18 or along > 10):
                reasons.append('RIB source outside the observed path origin corridor')
            error = cast.get('alignment_error_ms')
            if error is None or cast.get('cast_video_ms') is None:
                known = False
            else:
                # Infer the missing departure using this track's measured
                # speed, never a universal cast-to-smoke delay. A long missing
                # prefix remains unverified and cannot establish exact cast.
                if not usable_motion:
                    known = False
                    lower, upper = -math.inf, math.inf
                else:
                    launch_video_ms = rows[0]['video_ms']+min(0,along)/speed*1000
                    launch_error_ms = (18+summary['line_residual_px'])/speed*1000+100
                    lower, upper = launch_video_ms-launch_error_ms, launch_video_ms+launch_error_ms
                    if -along/speed > 2:
                        known = False
                if cast['cast_video_ms']+error < lower or cast['cast_video_ms']-error > upper:
                    reasons.append('Cast clock interval does not overlap departure inferred from observed motion')
        if not reasons:
            retained.append(cast['cast_id'])
        diagnostics.append({'cast_id': cast['cast_id'], 'player_id': cast['player_id'],
                            'retained': not reasons, 'source_checked': known,
                            'lateral_px': lateral, 'along_px': along,
                            'inferred_departure_video_ms': launch_video_ms,
                            'inferred_departure_error_ms': launch_error_ms,
                            'reasons': reasons or (['Compatible colour, departure timing and inferred origin corridor']
                                                  if known else ['Insufficient source/clock evidence; retained as unknown'])})
    checked = [d for d in diagnostics if d['retained']]
    resolved = bool(retained and palette and usable_motion and all(d['source_checked'] for d in checked))
    owners = {d['player_id'] for d in checked}
    unique_cast = resolved and len(retained) == 1
    association = {'status': 'inferred' if unique_cast else 'ambiguous' if retained else 'unknown',
                   'candidate_cast_ids': retained,
                   'reason': '原视频烟标记连续移动；结合逐回合队伍颜色、RIB 施放时间范围及起点走廊。'
                             '头像遮住的起始段仅作推断，停住不代表开始遮挡。'}
    return association, {'candidates': diagnostics, 'player_id': next(iter(owners)) if resolved and len(owners)==1 else None,
                         'cast_id': retained[0] if unique_cast else None,
                         'colour_calibration': calibration, 'motion': summary}


def read_overlay(map_id, round_num, config, base, root=ROOT):
    path = round_dir(map_id, round_num, root) / 'omen-flight.json'
    if not path.exists():
        return {'status': 'not_processed', 'by_cast': {}, 'fingerprint': None}
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if (value.get('map_id') != map_id or value.get('round_num') != round_num or value.get('version') != VERSION
                or value.get('fingerprint') != fingerprint(map_id, config, base, root)):
            return {'status': 'stale', 'by_cast': {}, 'fingerprint': None}
        for cast_id, records in value['by_cast'].items():
            for record in records:
                parsed = AbilityVisualSpatial.model_validate(record)
                if cast_id not in parsed.association.candidate_cast_ids:
                    raise ValueError('Omen path cast index mismatch')
        return {'status': 'processed', **value}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {'status': 'stale', 'by_cast': {}, 'fingerprint': None, 'reason': str(exc)}


def process_round(map_id, round_num, root=ROOT, *, force=False):
    from .skill_events import _base_without_skills, _round_events
    if map_id not in DEVELOPMENT_MAPS:
        raise ValueError('Unfrozen Omen scanner cannot process the holdout')
    config = json.loads((root / 'configs' / f'{map_id}.json').read_text(encoding='utf-8'))
    base = _base_without_skills(map_id, round_num, root)
    from .store import reviewed_alignment
    reviewed = reviewed_alignment(map_id, round_num, root)
    if reviewed and digest(reviewed['alignment']) != digest(base['alignment']):
        raise ValueError('Apply reviewed clock to upstream observations before Omen scan')
    existing = read_overlay(map_id, round_num, config, base, root)
    if not force and existing['status'] == 'processed':
        return {'map_id': map_id, 'round_num': round_num, 'status': 'cached', **existing['coverage']}
    expected = fingerprint(map_id, config, base, root)
    casts = [c for c in _round_events(map_id, round_num, config, alignment=base['alignment'])
             if c['ability_id'] == 'dark-cover']
    segments = segments_from(base['alignment'])
    ctx = context(map_id, round_num); _, replay = load_replay(map_id)
    from .smoke_layout import template as layout_template, check as check_layout
    layout_reference=layout_template(ctx['map_name'],config['minimap'])
    rnd = next(r for r in config['rounds'] if r['round_num'] == round_num)
    x, y, w, h = config['minimap']['rect']
    template = load_template(root)
    source = asset_path(config['video']['asset_id'], root)
    frame_ms = 1000/config['video']['fps']
    origins = {}
    teams = {p['player_id']: p['team'] for p in ctx['players']}
    for cast in casts:
        pos = cast.get('cast_pos_rib')
        if pos:
            point = rib_to_plot(pos['x'], pos['y'], replay['bounds'], replay['map'])
            pixel = inverse_points([point], config['minimap'])[0]-[x,y]
            origins[cast['cast_id']] = {'point_px': pixel.tolist(), 'team': teams[cast['player_id']]}
    requests = []
    for cast in casts:
        at = cast['cast_video_ms']
        if at is None:
            continue
        error = cast['alignment_error_ms'] or 0
        for sid, segment in enumerate(segments):
            if segment.kind == 'live' and segment.video_start_ms <= at < segment.video_end_ms:
                requests.append((sid, max(segment.video_start_ms,at-2000-error),
                                 min(segment.video_end_ms,at+10000+error)))
    windows = []
    for sid, start, end in sorted(requests):
        if windows and sid == windows[-1][0] and start <= windows[-1][2]:
            windows[-1] = (sid, windows[-1][1], max(end,windows[-1][2]))
        else:
            windows.append((sid,start,end))
    votes = []; decoded = {'coarse': 0, 'native': 0}

    def scan(start, end, sid, fps):
        result = []; continuity = 0
        for pts, image in frames(source, start, end, fps):
            if image.shape[:2] != (config['video']['height'],config['video']['width']):
                raise ValueError('Native video dimensions differ from calibration')
            mapped = map_time(segments, pts)
            live = (mapped is not None and round_header_visible(image, rnd)
                    and check_layout(image[y:y+h,x:x+w],layout_reference)['coordinate_transform_valid'])
            if not live:
                continuity += 1
            detected = candidates(image[y:y+h,x:x+w],template,TEMPLATE['min_score']) if live else []
            for candidate in detected:
                candidate.update(action_ms=mapped[0], alignment_error_ms=mapped[1])
            result.append({'video_ms': pts, 'live': live, 'segment_id': f'{sid}:{continuity}', 'candidates': detected})
            if fps and live and len(result)%5 == 1:
                votes.append({'votes': colour_votes(image,config,ctx,mapped[0])})
        decoded['coarse' if fps else 'native'] += len(result)
        return result

    refined = []
    for sid, start, end in windows:
        coarse = track(scan(start,end,sid,5), max_gap_ms=250)
        seeds = [p['video_ms'] for t in coarse for p in t]
        for a,b in refinement_windows(seeds,start,end,pad=500):
            refined.extend(track(scan(a,b,sid,None), max_gap_ms=1.6*frame_ms))
    calibration = resolve_colours(votes)
    by_cast, records, diagnostics = {}, [], []
    for rows in refined:
        summary = motion_summary(rows)
        if summary['observed_displacement_px'] < 12 or summary['line_residual_px'] > 5:
            continue
        association, detail = associate(rows,summary,casts,calibration,origins)
        samples = []
        for p in rows:
            point = project([[p['x']+x,p['y']+y]], config['minimap']['homography'])
            if point is None:
                continue
            at,error = map_time(segments,p['video_ms'])
            samples.append({'video_ms':p['video_ms'],'action_ms':at,'alignment_error_ms':error,
                            'observation_error_ms':frame_ms,'point':point[0]})
        if len(samples) < 3:
            continue
        uid = 'omen-flight-'+digest([config['video']['asset_id'],round_num,rows[0]['video_ms'],rows[0]['x'],rows[0]['y']])[:20]
        evidence = [{'asset_id':config['video']['asset_id'],'video_ms':s['video_ms'],'frame_ms':frame_ms,
                     'crop':config['minimap']['rect']} for s in samples[::max(1,len(samples)//12)]]
        record = {'id':uid,'kind':'path','coordinate_space':'plot_percent','map_asset_version':base['coordinate_version'],
                  'alignment_version':digest(base['alignment']),'samples':samples,'evidence':evidence,
                  'quality':{'status':'candidate','method':'observed','score':min(p['score'] for p in rows),
                             'time_error_ms':max(s['alignment_error_ms']+frame_ms for s in samples),
                             'spatial_error_percent':None,
                             'reason':'原生帧小地图烟标记路径；仅含连续可读采样。起点遮挡，图标大小不是烟半径，停住不是生效。'},
                  'association':association}
        AbilityVisualSpatial.model_validate(record)
        detail.update(id=uid,native_samples=len(samples),first_video_ms=samples[0]['video_ms'],last_video_ms=samples[-1]['video_ms'])
        if summary['arrival']:
            px=summary['arrival']['point_px']
            detail['motion']['arrival']['point_plot'] = project([[px[0]+x,px[1]+y]],config['minimap']['homography'])[0]
        records.append(record); diagnostics.append(detail)
        for cid in association['candidate_cast_ids']:
            by_cast.setdefault(cid,[]).append(record)
    coverage = {'rib_omen_casts':len(casts),'observed_path_fragments':len(records),
                'inferred_cast_paths':sum(r['association']['status']=='inferred' for r in records),
                'ambiguous_paths':sum(r['association']['status']=='ambiguous' for r in records),
                'observed_arrivals':sum(d['motion']['arrival'] is not None for d in diagnostics),
                'native_path_samples':sum(len(r['samples']) for r in records),
                'decoded_frames':decoded,'active_intervals_created':0,'research_confirmed':0}
    overlay = {'version':VERSION,'map_id':map_id,'round_num':round_num,'fingerprint':expected,
               'by_cast':by_cast,'records':records,'diagnostics':diagnostics,'coverage':coverage,
               'calibration':calibration,'alignment_version':digest(base['alignment']),
               'search_windows':windows,'template':TEMPLATE,
               'limitations':['Calibration examples, not independent accuracy validation',
                              'Missed or occluded animation remains unknown; search windows are not absence proof',
                              'Arrival and icon disappearance do not establish actual obstruction']}
    directory=round_dir(map_id,round_num,root)
    with locked(directory):
        current=_base_without_skills(map_id,round_num,root)
        current_config=json.loads((root/'configs'/f'{map_id}.json').read_text(encoding='utf-8'))
        if fingerprint(map_id,current_config,current,root) != expected:
            raise ValueError('Omen scan inputs changed while decoding')
        atomic_json(directory/'omen-flight-generations'/f'{digest(overlay)}.json',overlay)
        atomic_json(directory/'omen-flight.json',overlay)
    atomic_json(cache_root(root)/'omen-flight'/map_id/f'r{round_num:03d}-{expected[:16]}.json',overlay)
    return {'map_id':map_id,'round_num':round_num,'status':'processed',**coverage}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map',required=True);parser.add_argument('--rounds',type=int,nargs='+',required=True)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(4)
    from .skill_events import process_round as publish_skills
    for number in args.rounds:
        print(json.dumps(process_round(args.map,number,force=args.force)),flush=True)
        print(json.dumps(publish_skills(args.map,number)),flush=True)


if __name__=='__main__':
    main()
