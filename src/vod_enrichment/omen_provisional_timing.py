"""User-requested exploratory timing from previously saved same-map statistics.

This report does not publish activity intervals or calibrate official physics.
The arrival-to-body statistic is an appearance proxy, not verified obstruction.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from statistics import median

from src.team_analysis.minimap import rib_to_plot
from .attribution_features import inverse_points
from .replay import context
from .store import ROOT, atomic_json, digest, load

VERSION = 'omen-historical-provisional-2'


def for_payload(payload, root=ROOT):
    """Expose only current report rows; stale estimates cannot survive a correction."""
    path = root/'reports/omen-provisional-timing.json'
    if not path.exists():
        return {'status': 'not_processed', 'rows': []}
    try:
        report = json.loads(path.read_text(encoding='utf-8'))
        if report.get('version') != VERSION:
            return {'status': 'stale', 'rows': []}
        parameter_path = root/'reports/omen-distance.json'
        if (not parameter_path.exists() or report.get('parameter_digest') != digest(
                json.loads(parameter_path.read_text(encoding='utf-8')))):
            return {'status': 'stale', 'rows': []}
        matched = [r for r in report['rows'] if r['map_id'] == payload['map_id'] and r['round_num'] == payload['round_num']
                   and r.get('status') == 'provisional']
        current = [r for r in matched if r.get('generation') == payload['generation'] and r.get('revision') == payload['revision']]
        return {'status': 'stale' if len(current) != len(matched) else 'exploratory_not_validated',
                'version': report['version'], 'rows': current, 'formula': report['formula'], 'total_error_ms': None}
    except (ValueError, KeyError, OSError):
        return {'status': 'error', 'rows': []}


def calculate(cast_ms, distance_px, speed_stats, appearance_delay_ms):
    if distance_px < 0 or not all(math.isfinite(v) and v > 0 for v in speed_stats.values()):
        raise ValueError('Invalid distance or historical speed')
    travel = distance_px / speed_stats['median'] * 1000
    return {'estimated_arrival_action_ms': cast_ms + travel,
            'candidate_activation_action_ms': cast_ms + travel + appearance_delay_ms,
            'travel_ms': travel,
            'speed_only_sensitivity_action_ms': [cast_ms + distance_px / speed_stats[k] * 1000 + appearance_delay_ms
                                                for k in ('max', 'min')],
            'total_error_ms': None,
            'range_semantics': 'Historical speed extremes only; excludes unmeasured launch, appearance and geometry error. Not a confidence interval.'}


def position_targets(data, obs, cast_id):
    """Prefer reviewed positions, then settled bodies, without resolving ambiguity."""
    utilities = []
    for u in data.get('utility_instances', []):
        if u.get('cast_id') != cast_id or u.get('ability_id') != 'dark-cover':
            continue
        centers = [f['geometry']['center'] for f in u.get('geometry_frames', []) if f['geometry'].get('center')]
        if centers:
            utilities.append((u, (u['id'], [median(p[i] for p in centers) for i in (0, 1)], u.get('evidence', [])[:2])))
    spatial = []
    positions = []
    for collection, output in ((obs.get('visual_spatial', []), spatial),
                               (data.get('smoke_position_candidates', []), positions)):
        for p in collection:
            if (p.get('kind', 'point') == 'point' and p['quality']['status'] != 'unknown' and p.get('samples')
                    and p['association']['status'] in {'inferred', 'reviewed'}
                    and p['association']['candidate_cast_ids'] == [cast_id]):
                output.append((p, (p['id'], [median(s['point'][i] for s in p['samples']) for i in (0, 1)], p['evidence'])))
    manual = [target for p, target in utilities + spatial + positions if p.get('quality', {}).get('method') == 'manual']
    bodies = [target for p, target in positions if p.get('landing_status') == 'body_supported']
    # Multiple fragments are not silently averaged into one landing.
    selected = manual or bodies or [t for _, t in utilities] or [t for _, t in spatial] or [t for _, t in positions]
    return list({t[0]: t for t in selected}.values())


def build(root=ROOT):
    source = json.loads((root/'reports/omen-distance.json').read_text(encoding='utf-8'))
    rows = []
    for mid, stats in source['maps'].items():
        config = json.loads((root/'configs'/f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in config['rounds']:
            number = rnd['round_num']
            ctx = context(mid, number)
            casts = [c for c in ctx['casts'] if c['ability_id'] == 'dark-cover']
            if not casts:
                continue
            data, history = load(mid, number, root)
            observations = {o['cast_id']: o for o in (data or {}).get('ability_observations', [])}
            for cast in casts:
                row = {'map_id': mid, 'round_num': number, 'cast_id': cast['id'],
                       'cast_action_ms': cast['action_ms'], 'player_id': cast['player_id'],
                       'status': 'unknown', 'predictions': []}
                rows.append(row)
                obs = observations.get(cast['id'], {})
                targets = position_targets(data or {}, obs, cast['id'])
                speed = stats.get('observed_speed_px_s')
                delay = stats.get('arrival_to_body_mid_ms', {}).get('median')
                pos = obs.get('cast_pos_rib')
                if len(targets) > 1:
                    row.update(status='ambiguous_position', reason='multiple_positions_require_source_review',
                               candidate_position_ids=[target[0] for target in targets])
                    continue
                if not targets or not pos or speed is None or delay is None:
                    row['reason'] = 'missing_destination' if not targets else 'missing_origin_or_historical_parameters'
                    continue
                g = ctx['geometry']
                origin = rib_to_plot(pos['x'], pos['y'], g['bounds'], g['map_name'])
                for identifier, target, evidence in targets:
                    native = inverse_points([origin, target], config['minimap'])
                    distance = math.dist(native[0], native[1])
                    row['predictions'].append({'position_id': identifier, 'target_plot_percent': target,
                        'distance_native_px': distance, 'speed_native_px_s': speed['median'],
                        'appearance_delay_ms': delay, 'release_offset_assumed_ms': 0,
                        'evidence': evidence, **calculate(cast['action_ms'], distance, speed, delay)})
                row.update(status='provisional', revision=len(history), generation=data['generation'],
                           alignment_version=digest(data['alignment']))
    report = {'version': VERSION, 'status': 'exploratory_not_validated', 'parameter_source': 'reports/omen-distance.json',
        'parameter_digest': digest(source), 'parameters': source['maps'],
        'formula': 'RIB cast_action_ms + same-map native-pixel distance / historical median pixel speed * 1000 + historical arrival-to-body median',
        'assumptions': ['RIB cast is launch; offset provisionally zero.',
            'Observed body appearance is provisionally used as an activation proxy.',
            'Historical speeds are selected marker measurements, not official physical speed.',
            'No independent accuracy claim; height and delay uncertainty remain unmeasured.'],
        'video_alignment_error_added_to_action_prediction': False,
        'active_intervals_published': 0, 'holdout_processed': False,
        'counts': dict(Counter(r['status'] for r in rows)), 'rib_cues': len(rows), 'rows': rows}
    atomic_json(root/'reports/omen-provisional-timing.json', report)
    lines = ['# Omen 历史规律粗略计算', '', '仅为候选生成时间：不是已确认生效区间，误差尚未验证。', '',
        '公式：RIB 施放时间 + 同图像素距离 / 历史像素速度中位数 + 到达后烟体出现间隔中位数。',
        '临时假设 RIB 即发射、烟体出现即开始生效；两项均未验证。不把视频对齐 ±1.5 秒直接加到行动时间预测。', '',
        f"线索 {len(rows)} 条；可算 {report['counts'].get('provisional', 0)} 条；其余保留未知。", '',
        '| 地图 / 回合 | 施放 | RIB 秒 | 推算到达秒 | 候选生效秒 |', '|---|---|---:|---:|---:|']
    for r in rows:
        for p in r['predictions']:
            lines.append(f"| {r['map_id']} R{r['round_num']} | {r['cast_id']} | {r['cast_action_ms']/1000:.3f} | {p['estimated_arrival_action_ms']/1000:.3f} | {p['candidate_activation_action_ms']/1000:.3f} |")
    lines += ['', '复现：`.venv-vod/Scripts/python -m src.vod_enrichment.omen_provisional_timing`。全部未知项及参数来源见同名 JSON。']
    (root/'reports/omen-provisional-timing.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    result = build()
    print(json.dumps({'rib_cues': result['rib_cues'], 'counts': result['counts']}))
