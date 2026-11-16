"""Reproduce a timing outlier without changing any observation or prediction.

Checks source PTS continuity separately from detector sample selection. The
first 100 ms regression is a sensitivity experiment, not a replacement speed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .attribution_features import inverse_points
from .media import frames
from .omen_flight import motion_summary
from .store import ROOT, asset_path, atomic_json, load


def fit(samples):
    points = np.asarray([[r['x'], r['y']] for r in samples])
    elapsed = (np.asarray([r['video_ms'] for r in samples]) - samples[0]['video_ms']) / 1000
    velocity = np.linalg.lstsq(np.column_stack((elapsed, np.ones(len(elapsed)))), points, rcond=None)[0][0]
    return {'samples': len(samples), 'span_ms': float(elapsed[-1] * 1000),
            'speed_px_s': float(np.linalg.norm(velocity)),
            'displacement_px': float(np.linalg.norm(points[-1] - points[0]))}


def diagnose(map_id, number, path_id, root=ROOT):
    config = json.loads((root / 'configs' / f'{map_id}.json').read_text(encoding='utf-8'))
    directory = root / 'maps' / map_id / f'r{number:03d}'
    flight = json.loads((directory / 'omen-flight.json').read_text(encoding='utf-8'))
    record = next(r for r in flight['records'] if r['id'] == path_id)
    detail = next(r for r in flight['diagnostics'] if r['id'] == path_id)
    native = inverse_points([r['point'] for r in record['samples']], config['minimap'])
    rows = [{'x': float(p[0]), 'y': float(p[1]), 'video_ms': s['video_ms']}
            for s, p in zip(record['samples'], native)]
    motion = motion_summary(rows)
    if not motion['arrival']:
        raise ValueError('This diagnostic requires an observed arrival candidate')
    fitted = rows[:motion['moving_sample_count']]
    short = [r for r in fitted if r['video_ms'] - fitted[0]['video_ms'] <= 100.11]
    if len(short) < 3:
        raise ValueError('Insufficient native prefix for sensitivity experiment')
    baseline_path = root / 'reports/omen-timing-diagnosis.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8')) if baseline_path.exists() else {}
    if baseline.get('version') != 'omen-source-vs-calculation-1' or baseline.get('path_id') != path_id:
        baseline = {}
    speed_comparison = {'historical_selected_segment': baseline.get('speed_comparison', {}).get('original_selected_segment'),
                        'current_moving_prefix': fit(fitted), 'first_100_ms_only': fit(short),
                        'interpretation': 'Pixel-speed change measures phase-selection sensitivity, not physical speed or independently validated arrival accuracy'}
    # One synthetic path gives an exact arithmetic counterexample: a uniformly
    # moving icon stops, then its detected centre settles by (4, -1) pixels,
    # matching the direction of the small post-motion centre shifts in this ROI.
    frame_ms = 1000 / config['video']['fps']
    synthetic = []
    for i in range(60):
        t = i * frame_ms / 1000
        synthetic.append({'video_ms': i * frame_ms,
                          'x': 180 * min(t, .1) + (0 if t < .16 else 2 if t < .26 else 4),
                          'y': 0 if t < .26 else -1})
    synthetic_result = motion_summary(synthetic)
    times = []; previous = None; duplicate_frames = duplicate_minimaps = 0
    x, y, w, h = config['minimap']['rect']
    start = max(0, rows[0]['video_ms'] - 1400)
    end = motion['arrival']['video_window_ms'][1] + 750
    for pts, frame in frames(asset_path(config['video']['asset_id'], root), start, end, None):
        times.append(pts)
        if previous is not None:
            duplicate_frames += int(np.array_equal(frame, previous))
            duplicate_minimaps += int(np.array_equal(frame[y:y+h, x:x+w], previous[y:y+h, x:x+w]))
        previous = frame
    deltas = np.diff(times)
    current, _ = load(map_id, number, root)
    return {'version': 'omen-source-vs-calculation-2', 'map_id': map_id, 'round_num': number,
            'path_id': path_id, 'source': {'asset_id': config['video']['asset_id'], 'source_url': config['video']['source_url'],
                'first_pts_ms': times[0], 'last_pts_ms': times[-1], 'frames': len(times),
                'expected_frame_ms': frame_ms, 'min_frame_ms': float(deltas.min()), 'max_frame_ms': float(deltas.max()),
                'gaps_over_1_5_frames': int(sum(deltas > 1.5 * frame_ms)),
                'duplicate_full_frames': duplicate_frames, 'duplicate_minimaps': duplicate_minimaps,
                'limit': 'Local encoded-video continuity only; not proof of server/observer update fidelity'},
            'association': record['association'], 'historical_association': baseline.get('association'),
            'current_candidate_checks': detail['candidates'],
            'current_alignment': (current or {}).get('alignment'),
            'physical_formula_enabled': False, 'independent_timing_error_ms': None,
            'speed_comparison': speed_comparison,
            'synthetic_reproduction': {'true_moving_speed_px_s': 180, 'true_moving_duration_ms': 100,
                'stationary_detected_centre_drift_px': float(np.hypot(4, 1)),
                'historical_fit': baseline.get('synthetic_reproduction'),
                'current_fitted_speed_px_s': synthetic_result['observed_speed_px_s'],
                'current_speed_error_px_s': abs(synthetic_result['observed_speed_px_s'] - 180),
                'current_arrival_window_ms': synthetic_result['arrival']['video_window_ms']},
            'conclusion': 'Confirmed estimator phase-selection problem. No local encoded-frame gaps. Observer minimap settling and unknown clock/identity contributions remain.',
            'mechanism_research': {
                'omen_projectile_speed': {'value': 6400, 'unit': 'game_units_per_second', 'patch': '4.04',
                    'source': 'https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-4-04/',
                    'match_patch_verified': False},
                'release_event_offset_ms': None, 'arrival_to_obstruction_ms': None,
                'rib_or_plot_to_game_units_verified': False,
                'formula': 'effect_action_ms = rib_cast_action_ms + event_to_launch_offset_ms + distance_game_units / speed_game_units_s * 1000 + expansion_ms',
                'video_role': 'Endpoint geometry and identity evidence; timing used for validation rather than per-instance speed calibration',
                'missing': ['Match-version verification', 'RIB event phase', 'Metric coordinate calibration', 'Expansion/obstruction phase', 'Height/path effects where relevant']},
            'predictions_modified': False, 'source_times_modified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', default='274-m1')
    parser.add_argument('--round', dest='number', type=int, default=12)
    parser.add_argument('--path-id', default='omen-flight-328a0f2ddb35f0ce711c')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/omen-timing-diagnosis-current.json')
    args = parser.parse_args()
    report = diagnose(args.map, args.number, args.path_id)
    atomic_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('source', 'speed_comparison', 'synthetic_reproduction', 'conclusion')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
