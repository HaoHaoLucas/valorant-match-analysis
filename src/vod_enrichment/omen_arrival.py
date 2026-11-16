"""Forward Omen arrival estimates: cast + projected distance / measured speed.

Mechanics specify distance-dependent travel. The native track calibrates units;
no game-unit constant is silently applied to minimap pixels. These derived
estimates never overwrite observed arrivals, RIB events or activation intervals.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from src.team_analysis.minimap import rib_to_plot
from .alignment import segments_from
from .attribution_features import inverse_points
from .omen_flight import DEVELOPMENT_MAPS, motion_summary
from .store import ROOT, atomic_json, digest

VERSION = 'omen-distance-arrival-1'
MECHANIC_SOURCE = 'https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-2-0/'
# User-selected scope for this enrichment task, not a claim that every other
# smoke has zero travel/deployment delay. Cove must use its own versioned model;
# its post-11.10 placement/shield stages must not inherit an Omen track or speed.
DISTANCE_TIMING_SCOPE = {
    'dark-cover': {'agent': 'omen', 'status': 'enabled', 'model': 'native_omen_marker'},
    'cove': {'agent': 'harbor', 'status': 'pending_ability_specific_model',
             'version_reference': 'https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-10/'},
}


def predict(cast, motion, origin, segment):
    """Use a single live segment's clock rate; never extrapolate through replay."""
    arrival = motion.get('arrival')
    speed = motion.get('observed_speed_px_s')
    if not arrival or origin is None or speed is None or not math.isfinite(speed) or speed <= 0:
        return {'status': 'unknown', 'reason': '缺少目的地、施放源点或可用飞行速度'}
    distance = math.dist(origin, arrival['point_px'])
    travel_video = 1000 * distance / speed
    rate = ((segment.action_end_ms - segment.action_start_ms)
            / (segment.video_end_ms - segment.video_start_ms))
    travel_action = travel_video * rate
    predicted_action = cast['cast_action_ms'] + travel_action
    # A matching tolerance, not a measured 95% error bound. Mirrors the current
    # source corridor allowance and retains clock error as a separate term.
    tolerance_video = (18 + motion['line_residual_px']) / speed * 1000 + 100
    def to_video(action):
        if segment.action_start_ms <= action < segment.action_end_ms:
            return segment.video_start_ms + (action - segment.action_start_ms) / rate
        return None
    window = {'earliest_ms': to_video(predicted_action - segment.error_ms - tolerance_video * rate),
              'latest_ms': to_video(predicted_action + segment.error_ms + tolerance_video * rate)}
    predicted_video = to_video(predicted_action)
    # A cast outside the path's live segment could span a cut. Keep game time,
    # but do not claim a source-video timestamp for that extrapolation.
    if to_video(cast['cast_action_ms']) is None:
        predicted_video = None
        window = {'earliest_ms': None, 'latest_ms': None}
    observed = arrival['video_window_ms']
    compatible = None
    if predicted_video is not None and None not in window.values():
        compatible = window['earliest_ms'] <= observed[1] and observed[0] <= window['latest_ms']
    return {'status': 'inferred', 'formula': 'cast_action_ms + distance_px / speed_px_per_action_second * 1000',
            'source_distance_px': distance, 'speed_px_per_video_second': speed,
            'speed_px_per_action_second': speed / rate,
            'speed_source': 'native_moving_marker', 'travel_ms': travel_action,
            'cast_action_ms': cast['cast_action_ms'], 'predicted_action_ms': predicted_action,
            'predicted_video_ms': predicted_video, 'predicted_video_window_ms': window,
            'observed_arrival_video_window_ms': {'earliest_ms': observed[0], 'latest_ms': observed[1]},
            'alignment_error_ms': segment.error_ms,
            'model_tolerance_ms': tolerance_video * rate,
            'tolerance_kind': 'uncalibrated_matching_allowance',
            'time_compatible': compatible,
            'release_offset_ms': 0, 'release_assumption': 'rib_cast_is_projectile_launch',
            'activation_inferred': False,
            'reason': '按飞行距离计算到达；速度来自本条原生动画。展开、生效另行判断。'}


def estimates(payload, config):
    """Derive from the currently materialized payload, including manual edits.

    No persistent overlay or cache can survive an upstream edit accidentally.
    Only existing Omen visual paths are used; the independent holdout stays dark.
    """
    result = {'version': VERSION, 'mechanic_source': MECHANIC_SOURCE, 'records': [],
              'distance_timing_scope': DISTANCE_TIMING_SCOPE,
              'other_smokes': 'no_caster_distance_correction; deployment_and_activation_remain_separate',
              'status': 'available', 'input_generation': payload.get('generation'),
              'revision': payload.get('revision', 0)}
    if payload.get('map_id') not in DEVELOPMENT_MAPS:
        result['status'] = 'not_processed'
        return result
    observations = [o for o in payload.get('ability_observations', [])
                    if o['ability_id'] == 'dark-cover' and o.get('agent') == 'omen']
    paths = [(o, p) for o in observations for p in o.get('visual_spatial', [])
             if p['id'].startswith('omen-flight-') and p['kind'] == 'path'
             and o['cast_id'] in p['association']['candidate_cast_ids']]
    if not paths:
        return result
    if not config:
        result['status'] = 'missing_calibration'
        return result
    segments = segments_from(payload.get('alignment', []))
    alignment_version = digest(payload.get('alignment', []))
    seen = set()
    for cast, path in paths:
        key = (cast['cast_id'], path['id'])
        if key in seen:
            continue
        seen.add(key)
        row = {'path_id': path['id'], 'cast_id': cast['cast_id'], 'player_id': cast['player_id'],
               'status': 'unknown', 'reason': '缺少连续可读轨迹', 'association_status': path['association']['status'],
               'evidence': path.get('evidence', [])[:2]}
        result['records'].append(row)
        if (path.get('alignment_version') != alignment_version
                or path.get('map_asset_version') != payload.get('coordinate_version')
                or not path.get('evidence')
                or any(e['asset_id'] != payload['source'].get('asset_id') for e in path['evidence'])):
            row['reason'] = '轨迹素材、底图或对齐版本已变化'
            continue
        samples = path['samples']
        if len(samples) < 3:
            continue
        segment = next((s for s in segments if s.kind == 'live'
                        and s.video_start_ms <= samples[0]['video_ms']
                        and samples[-1]['video_ms'] < s.video_end_ms), None)
        if segment is None or any(b['video_ms'] <= a['video_ms'] or
                b['video_ms'] - a['video_ms'] > 1.6 * (a.get('observation_error_ms') or 0) + .01
                for a, b in zip(samples, samples[1:])):
            row['reason'] = '轨迹跨越不可读间隔或非直播片段'
            continue
        native = inverse_points([s['point'] for s in samples], config['minimap'])
        rows = [{'video_ms': s['video_ms'], 'x': float(p[0]), 'y': float(p[1])}
                for s, p in zip(samples, native)]
        motion = motion_summary(rows)
        if motion['observed_displacement_px'] < 12 or motion['line_residual_px'] > 5:
            row['reason'] = '可测飞行段不足或轨迹偏离直线'
            continue
        pos = cast.get('cast_pos_rib')
        origin = None
        if pos:
            geometry = payload['geometry']
            point = rib_to_plot(pos['x'], pos['y'], geometry['bounds'], geometry['map_name'])
            origin = inverse_points([point], config['minimap'])[0].tolist()
        row.update(predict(cast, motion, origin, segment))
        # Preserve the existing spatial/colour constraints; a forward estimate
        # is not permission to select the nearest candidate or reassign a smoke.
        if origin is not None:
            delta = np.asarray(origin) - np.asarray(motion['first_point_px'])
            direction = motion['direction']
            lateral = abs(float(delta[0] * direction[1] - delta[1] * direction[0]))
            along = float(delta @ np.asarray(direction))
            row['source_corridor_compatible'] = lateral <= 18 and along <= 10
    return result


def for_payload(payload, root=ROOT):
    mid = payload.get('map_id')
    # Ordinary rounds with no Omen path and all holdouts require no disk reads.
    try:
        config = None
        if mid in DEVELOPMENT_MAPS and any(p['id'].startswith('omen-flight-')
                for o in payload.get('ability_observations', []) for p in o.get('visual_spatial', [])):
            path = root / 'configs' / f'{mid}.json'
            if path.exists():
                config = json.loads(path.read_text(encoding='utf-8'))
        return estimates(payload, config)
    except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as exc:
        # A broken calibration is local to this derived view, not a reason to
        # hide the ultimate timeline, existing geometry or correction history.
        return {'version': VERSION, 'status': 'error', 'records': [],
                'reason': f'距离到达推算不可用：{type(exc).__name__}'}


def residual_summary(rows):
    """Retain ambiguous comparisons but never mix them into resolved metrics.

    Group membership uses existing attribution, not residual size. Both groups
    remain selected internal comparisons, not independently labelled accuracy.
    """
    buckets = {'all_candidates': [], 'resolved_association': [], 'unresolved_association': []}
    for row in rows:
        predicted = row.get('predicted_video_ms')
        observed = row.get('observed_arrival_video_window_ms') or {}
        lo, hi = observed.get('earliest_ms'), observed.get('latest_ms')
        if row.get('status') != 'inferred' or None in (predicted, lo, hi):
            continue
        value = {'path_id': row['path_id'], 'cast_id': row['cast_id'],
                 'signed_ms': predicted - (lo + hi) / 2}
        value['absolute_ms'] = abs(value['signed_ms'])
        buckets['all_candidates'].append(value)
        resolved = row.get('association_status') in {'inferred', 'reviewed'}
        buckets['resolved_association' if resolved else 'unresolved_association'].append(value)
    result = {'kind': 'selected_internal_arrival_comparison', 'independent_accuracy': None,
              'selection': 'Existing association status only; no residual-size exclusion'}
    for key, members in buckets.items():
        values = sorted(v['absolute_ms'] for v in members)
        result[key] = {'n': len(values), 'median_ms': median(values) if values else None,
                       'p95_ms': values[math.ceil(.95 * len(values)) - 1] if values else None,
                       'maximum_ms': max(values) if values else None,
                       'within_100_ms': sum(v <= 100 for v in values),
                       'largest_cases': sorted(members, key=lambda v: v['absolute_ms'], reverse=True)[:5]}
    return result


def main():
    from .replay import context
    from .store import load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/omen-arrival.json')
    args = parser.parse_args()
    report = {'version': VERSION, 'rounds': [], 'holdout_processed': False,
              'source_times_modified': False, 'active_intervals_created': 0}
    for mid in sorted(DEVELOPMENT_MAPS):
        config = json.loads((ROOT / 'configs' / f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in config['rounds']:
            number = rnd['round_num']
            data, history = load(mid, number)
            payload = context(mid, number) | (data or {}) | {'revision': len(history)}
            result = estimates(payload, config)
            report['rounds'].append({'map_id': mid, 'round_num': number, **result})
    rows = [r for round_ in report['rounds'] for r in round_['records']]
    report['counts'] = dict(Counter(r['status'] for r in rows))
    report['predicted_unique_casts'] = len({r['cast_id'] for r in rows if r['status'] == 'inferred'})
    report['temporal_conflicts'] = sum(r.get('time_compatible') is False for r in rows)
    report['arrival_residuals'] = residual_summary(rows)
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rounds'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
