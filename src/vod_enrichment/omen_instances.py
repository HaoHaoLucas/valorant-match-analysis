"""Cast-centred Omen estimates derived AFTER corrections, without video decoding.

Coordinates are observed; identity and timing can be hypotheses. The assignment
score orders evidence, it is not a calibrated probability. Raw observations and
confirmed activity are never changed by this display/export layer.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.team_analysis.minimap import rib_to_plot
from .attribution_features import inverse_points
from .omen_provisional_timing import calculate
from .store import ROOT, atomic_json, digest, load

VERSION = 'omen-cast-instances-1'
MAPS = ('270-m1', '270-m2', '274-m1', '274-m2')
DURATION_MS = 15000
DURATION_SOURCE = 'https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-0-50/'


@lru_cache(maxsize=12)
def _read(path, stamp):
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=lambda _: None)


def read_current(path):
    return _read(str(path.resolve()), path.stat().st_mtime_ns) if path.exists() else {}


def parameters(mid, root=ROOT):
    source = read_current(root/'reports/omen-distance.json')
    stats = source.get('maps', {}).get(mid, {})
    return {'version': 'same-map-history-duration-1', 'source': 'reports/omen-distance.json',
            'source_digest': digest(source), 'speed_px_s': stats.get('observed_speed_px_s'),
            'expansion_ms': stats.get('arrival_to_body_mid_ms', {}).get('median'),
            'release_offset_assumed_ms': 0, 'duration_ms': DURATION_MS,
            'duration_source': DURATION_SOURCE, 'match_patch_verified': False,
            'duration_origin_verified': False, 'height_modelled': False,
            'total_error_ms': None}


def estimate(cast, point, origin, config, model):
    speed, delay = model.get('speed_px_s'), model.get('expansion_ms')
    if origin is None or not config.get('minimap') or not speed or delay is None:
        return None
    # Invalid/stale parameters must not take down the position API or export.
    try:
        values = [speed[k] for k in ('min', 'median', 'max')]
        if (not all(math.isfinite(v) and v > 0 for v in values)
                or not values[0] <= values[1] <= values[2]
                or not math.isfinite(delay) or delay < 0
                or not math.isfinite(model['duration_ms']) or model['duration_ms'] <= 0):
            return None
    except (KeyError, TypeError):
        return None
    native = inverse_points([origin, point], config['minimap'])
    distance = math.dist(native[0], native[1])
    prediction = calculate(cast['action_ms'], distance, speed, delay)
    return {**prediction, 'start_ms': prediction['candidate_activation_action_ms'],
            'end_ms': prediction['candidate_activation_action_ms'] + model['duration_ms'],
            'distance_native_px': distance, 'duration_ms': model['duration_ms'],
            'status': 'estimated', 'parameter_digest': digest(model)}


def observations(payload, config):
    """Current corrected point evidence, including legacy/manual destinations."""
    records = list(payload.get('smoke_position_candidates', []))
    for obs in payload.get('ability_observations', []):
        if obs.get('ability_id') == 'dark-cover':
            records += obs.get('visual_spatial', [])
    for item in payload.get('utility_instances', []):
        if item.get('ability_id') != 'dark-cover' or not item.get('cast_id'):
            continue
        samples = [{'point': f['geometry']['center'], 'action_ms': f['action_ms'],
                    'video_ms': f.get('evidence', {}).get('video_ms', 0)}
                   for f in item.get('geometry_frames', []) if f['geometry'].get('center')]
        if samples:
            records.append({**item, 'samples': samples, 'kind': 'point',
                'association': {'status': 'reviewed' if item.get('quality', {}).get('method') == 'manual' else 'inferred',
                                'candidate_cast_ids': [item['cast_id']]}})
    found = {}
    alignment = digest(payload.get('alignment', []))
    for p in records:
        if (p.get('kind', 'point') != 'point' or p.get('quality', {}).get('status') == 'unknown'
                or not p.get('samples') or (p.get('alignment_version') and p['alignment_version'] != alignment)):
            continue
        if 'dark-cover' not in p.get('compatible_ability_ids', ['dark-cover']):
            continue
        samples = [s for s in p['samples'] if s.get('point') is not None and s.get('action_ms') is not None]
        if not samples:
            continue
        center = [median(s['point'][i] for s in samples) for i in (0, 1)]
        native = list(map(float, inverse_points([center], config['minimap'])[0]))
        association = p.get('association', {})
        manual = p.get('quality', {}).get('method') == 'manual'
        found[p['id']] = {'id': p['id'], 'point': center, 'native': native,
            'start': min(s['action_ms'] for s in samples), 'end': max(s['action_ms'] for s in samples),
            'error': max((s.get('alignment_error_ms') or 0 for s in samples), default=0),
            'casts': association.get('candidate_cast_ids', []), 'association': association.get('status', 'unknown'),
            'manual': manual, 'body': p.get('landing_status') == 'body_supported',
            'onset': bool(p.get('appearance')), 'path': bool(p.get('supporting_path_ids')),
            'marker': p.get('position_basis') == 'terminal_marker' or any(
                x.startswith('smoke-position-') for x in [p['id'], *p.get('legacy_ids', [])]),
            'quality': p.get('quality', {}).get('score', 0), 'evidence': p.get('evidence', []),
            'legacy_ids': p.get('legacy_ids', [])}
    return sorted(found.values(), key=lambda p: (p['start'], p['id']))


def episodes(points):
    """Aggregate local fragments; new release evidence always starts an episode.

    Complete-link centre tests prevent chaining two nearby, overlapping smokes.
    Longer gaps are attached only after an exact cast has been selected.
    """
    groups = []
    for p in points:
        options = [g for g in groups if p['start'] - max(x['end'] for x in g) <= 2000
                   and all(math.dist(p['native'], x['native']) <= 3 for x in g)
                   and not (p['onset'] and any(x['onset'] for x in g))
                   and not (p['marker'] and any(x['marker'] and x['end'] < p['start'] for x in g))
                   and not any(x['manual'] and p['manual'] and set(x['casts']).isdisjoint(p['casts']) for x in g)]
        if len(options) == 1:
            options[0].append(p)
        else:
            groups.append([p])
    return groups


def edge(cast, group, origin, config, model, cast_lookup):
    cid = cast['id']
    manual = [p for p in group if p['manual'] and p['association'] == 'reviewed']
    if any(cid not in p['casts'] for p in manual):
        return None
    # An independently resolved other ability/owner is not a timing hypothesis.
    if any(p['association'] == 'reviewed' and cid not in p['casts'] for p in group):
        return None
    manual_positions = [p for p in group if p['manual']]
    eligible = manual_positions or group
    body = [p for p in eligible if p['body']]
    sources = manual or body or eligible
    if not sources:
        return None
    point = [median(p['point'][i] for p in sources) for i in (0, 1)]
    timing = estimate(cast, point, origin, config, model)
    start, end = min(p['start'] for p in group), max(p['end'] for p in group)
    tolerance = max(p['error'] for p in group) + 2000
    if timing:
        arrival, active = timing['estimated_arrival_action_ms'], timing['start_ms']
        expected = arrival if not body else active
        residual = abs(start - expected) if any(p['onset'] or p['marker'] for p in group) else max(0, expected-end, start-timing['end_ms'])
        if not manual and (end < arrival-tolerance or start > timing['end_ms']+tolerance):
            return None
    else:
        residual = abs(start-cast['action_ms'])
        if not manual and not cast['action_ms']-tolerance <= start <= cast['action_ms']+30000+tolerance:
            return None
    supported = [p for p in group if cid in p['casts'] and p['association'] in {'inferred', 'reviewed'}]
    # Colour/continuous transition evidence outranks time, even under rough clocks.
    colour = any(p['marker'] for p in supported)
    path = any(p['path'] for p in supported)
    # A previous automatic candidate list is evidence, never a hard exclusion.
    # Otherwise the round-wide search cannot recover an omitted correct cast.
    tier = 4 if manual_positions else 3 if colour else 2 if path else 0
    time_score = 1/(1+residual/max(1, tolerance))
    visual = max(p['quality'] for p in sources)
    confidence = 'reviewed' if manual else 'supported' if tier in (2, 3) else 'low'
    return {'point': point, 'timing': timing, 'tier': tier,
            'time_score': time_score, 'visual_score': visual, 'confidence': confidence,
            'reason': 'manual_position_only' if manual_positions and not manual else ['manual_review', 'marker_or_colour', 'path_source', 'existing_association', 'time_and_shape_only'][
                0 if manual else 1 if colour else 2 if path else 3 if supported else 4],
            'observation_ids': [p['id'] for p in group],
            'position_basis': 'manual' if manual_positions else 'smoke_body' if body else 'terminal_marker'}


def derive(payload, config, model):
    model = json.loads(json.dumps(model), parse_constant=lambda _: None)
    casts = [c for c in payload.get('casts', []) if c['ability_id'] == 'dark-cover']
    result = {'version': VERSION, 'status': 'available', 'coordinate_space': 'plot_percent',
        'time_origin': 'rib_action_phase_ms', 'parameters': model, 'parameter_digest': digest(model),
        'generation': payload.get('generation'), 'revision': payload.get('revision', 0), 'rows': [],
        'assumptions': ['release_offset_zero', 'same_map_historical_pixel_speed',
            'appearance_delay_used_for_activation', 'duration_15000_from_estimated_activation',
            'match_patch_and_height_unverified'], 'research_confirmed': False}
    if payload['map_id'] not in MAPS:
        return {**result, 'status': 'not_processed'}
    if not casts:
        return result
    points = observations(payload, config) if config.get('minimap') else []
    groups = episodes(points)
    all_casts = {c['id']: c for c in payload.get('casts', [])}
    obs = {o['cast_id']: o for o in payload.get('ability_observations', [])}
    origins = {}
    edges = {}
    for i, cast in enumerate(casts):
        pos = obs.get(cast['id'], {}).get('cast_pos_rib')
        origins[i] = list(rib_to_plot(pos['x'], pos['y'], payload['geometry']['bounds'], payload['geometry']['map_name'])) if pos else None
        for j, group in enumerate(groups):
            e = edge(cast, group, origins[i], config, model, all_casts)
            if e:
                edges[i, j] = e
    # Lexicographic evidence tiers across the WHOLE round, with dummy unmatched
    # columns. One episode/one release marker cannot be assigned to two casts.
    base = (len(casts)+1)*100
    scores = np.zeros((len(casts), len(groups)+len(casts)))
    scores[:, :len(groups)] = -1
    for (i, j), e in edges.items():
        scores[i, j] = base**e['tier'] + .9*e['time_score'] + .09*e['visual_score']
    assigned = {int(i): int(j) for i, j in zip(*linear_sum_assignment(scores, maximize=True))
                if (int(i), int(j)) in edges}
    used_groups = set(assigned.values())
    for i, cast in enumerate(casts):
        choices = sorted(((j, e) for (ci, j), e in edges.items() if ci == i),
                         key=lambda je: (-scores[i, je[0]], groups[je[0]][0]['id']))
        chosen = assigned.get(i)
        row = {'id': 'omen-'+cast['id'], 'cast_id': cast['id'], 'player_id': cast['player_id'],
            'player': next((p for p in payload.get('players', []) if p['player_id'] == cast['player_id']), None),
            'origin_plot_percent': origins[i],
            'cast_action_ms': cast['action_ms'], 'center_plot_percent': None, 'position_basis': None,
            'status': 'missing_position', 'confidence': 'unknown', 'reason': 'no_compatible_visual_position',
            'observation_ids': [], 'evidence': [], 'estimate': None, 'alternatives': [],
            'revision': result['revision']}
        for j, e in choices:
            if j != chosen:
                row['alternatives'].append({'center_plot_percent': e['point'], 'observation_ids': e['observation_ids'],
                    'reason': e['reason'], 'confidence': e['confidence'], 'reserved_by_other_cast': j in used_groups})
        if chosen is not None:
            e = edges[i, chosen]
            members = list(groups[chosen])
            # A detached, unclaimed body may support an established cast over a
            # longer occlusion, but cannot steal another release episode.
            if e['timing']:
                for j, group in enumerate(groups):
                    if j in used_groups or any(p['marker'] or p['onset'] for p in group):
                        continue
                    if (i, j) not in edges:
                        continue
                    if all(math.dist(p['native'], q['native']) <= 3 for p in group for q in groups[chosen]) and all(
                            e['timing']['start_ms']-p['error'] <= p['start'] <= e['timing']['end_ms']+p['error'] for p in group):
                        # Only attach if no other selected cast has the same
                        # location and a compatible lifetime (same-place recast).
                        competitors = [ci for ci, gj in assigned.items() if ci != i and (ci, j) in edges and
                            math.dist(edges[ci, gj]['point'], e['point']) < .75]
                        if not competitors:
                            members += group
            evidence = {digest(v): v for p in members for v in p['evidence']}
            confidence = e['confidence']
            # Multiple plausible events with equally strong identity evidence
            # remain a low-confidence top choice, not a probability claim.
            competing = [v for (ci, gj), v in edges.items() if gj == chosen and ci != i and v['tier'] >= e['tier']]
            if competing and confidence != 'reviewed':
                confidence = 'low'
            row.update(center_plot_percent=e['point'], position_basis=e['position_basis'],
                status='estimated' if e['timing'] else 'located', confidence=confidence,
                reason=e['reason'] if e['timing'] else 'missing_origin_or_parameters',
                observation_ids=sorted({p['id'] for p in members}), evidence=list(evidence.values()),
                estimate=e['timing'])
            row['association_alternatives'] = [{'cast_id': casts[ci]['id'], 'player_id': casts[ci]['player_id'],
                'reason': v['reason']} for (ci, gj), v in edges.items() if gj == chosen and ci != i]
        result['rows'].append(row)
    result['counts'] = dict(Counter(r['status'] for r in result['rows']))
    return result


def candidate_for_payload(payload, root=ROOT):
    from . import omen_cast_instances, omen_cast_tracks
    config = read_current(root/'configs'/f"{payload['map_id']}.json")
    artifact = {'status': 'not_processed', 'tracks': [], 'casts': []}
    if (payload['map_id'] in MAPS and config.get('minimap') and payload.get('geometry')
            and payload.get('generation') != 'absent' and any(c['ability_id']=='dark-cover' for c in payload.get('casts', []))):
        artifact = omen_cast_tracks.current(payload, config, root)
    payload={**payload,'manual_cast_bindings':read_current(root/'reports/manual-omen-bindings.json').get('bindings',{})}
    return omen_cast_instances.derive(payload, config, parameters(payload['map_id'], root), artifact)


def for_payload(payload, root=ROOT, *, candidate=None):
    rollout = read_current(root/'reports/omen-cast-rollout.json')
    if rollout.get('enabled'):
        candidate = candidate or candidate_for_payload(payload, root)
        key = f"{payload['map_id']}:r{payload['round_num']}"
        if (candidate.get('track_artifact_status') == 'available' and candidate.get('track_fingerprint')
                == rollout.get('approved_fingerprints', {}).get(key)
                and candidate.get('selector_digest') == rollout.get('selector_digest')):
            return {**candidate, 'selection_mode': 'cast_anchored_accepted'}
    result = derive(payload, read_current(root/'configs'/f"{payload['map_id']}.json"), parameters(payload['map_id'], root))
    return {**result, 'selection_mode': 'legacy_until_acceptance',
            'rollout_reason_codes': rollout.get('reason_codes', ['native_validation_pending'])}


def build(root=ROOT):
    from .replay import context
    rounds = []
    for mid in MAPS:
        cfg = read_current(root/'configs'/f'{mid}.json')
        for rnd in cfg['rounds']:
            n = rnd['round_num']
            data, history = load(mid, n, root)
            payload = context(mid, n) | (data or {}) | {'revision': len(history)}
            result = for_payload(payload, root)
            atomic_json(root/'maps'/mid/f'r{n:03d}'/'omen-smokes.json', result)
            rounds.append({'map_id': mid, 'round_num': n, **result})
    report = {'version': VERSION, 'rounds': rounds, 'holdout_processed': False,
              'counts': dict(Counter(r['status'] for rnd in rounds for r in rnd['rows']))}
    atomic_json(root/'reports/omen-smokes.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(build()['counts']))
