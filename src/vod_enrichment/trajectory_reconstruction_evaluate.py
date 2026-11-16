"""Independent sidecar scoring on supplied exact-PTS references.

Real invisible positions are unscorable unless an external reference is explicitly
declared. Synthetic masking retains originally visible truth in a separate object.
No implicit RIB reads, nearest-frame matching, or detection->single-UID mapping.
"""
from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict

from .trajectory_reconstruction_solver import _point


def _quantile(values, q):
    if not values:
        return None
    xs = sorted(values)
    index = (len(xs)-1)*q
    lo = int(index)
    return xs[lo]+(xs[min(lo+1, len(xs)-1)]-xs[lo])*(index-lo)


def _contains(point, uncertainty):
    if not uncertainty:
        return None
    polygons = uncertainty.get('regions', [])
    if not polygons:
        return None
    x, y = point
    for poly in polygons:
        inside = False
        for a, b in zip(poly, poly[1:]+poly[:1]):
            cross = (x-a[0])*(b[1]-a[1])-(y-a[1])*(b[0]-a[0])
            if abs(cross) < 1e-9 and min(a[0], b[0]) <= x <= max(a[0], b[0]) and min(a[1], b[1]) <= y <= max(a[1], b[1]):
                return True
            if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
                inside = not inside
        if inside:
            return True
    return False


def evaluate_reconstruction(sidecar: dict, references: list[dict], *, radius=3.0, max_support_ms=200.0) -> dict:
    """Score references with round_uid,video_ms,player_uid,position,visible.

    Optional reference fields: truth_source ('synthetic_mask' or 'external'),
    life_state, observation_id and position_evaluable. Units are plot-percent.
    ID precision uses explicit observation_id relations; shared sets stay sets.
    """
    if not math.isfinite(radius) or not math.isfinite(max_support_ms) or radius <= 0 or max_support_ms <= 0:
        raise ValueError('Positive scoring radius/support required')
    frames = sidecar.get('frames', [])
    frame_keys = [(f['round_uid'], f['video_ms']) for f in frames]
    if len(set(frame_keys)) != len(frame_keys):
        raise ValueError('Duplicate reconstruction frame')
    index = {(f['round_uid'], f['video_ms'], p['player_uid']): p for f in frames for p in f['players']}
    if len(index) != sum(len(f['players']) for f in frames):
        raise ValueError('Duplicate reconstruction player/PTS')
    if any(not math.isfinite(f['video_ms']) or f['video_ms'] < 0 for f in frames):
        raise ValueError('Reconstruction PTS must be finite and nonnegative')
    counts, milliseconds, positions, nondead, duration_non_dead, duration_position = Counter(), Counter(), 0, 0, 0., 0.
    by_round = defaultdict(list)
    for f in frames:
        by_round[f['round_uid']].append(f)
    for ff in by_round.values():
        ff.sort(key=lambda f: f['video_ms'])
        for i, frame in enumerate(ff):
            support = min(max_support_ms, ff[i+1]['video_ms']-frame['video_ms']) if i+1 < len(ff) else 0
            for p in frame['players']:
                source = p.get('position_source') or 'dead_or_unestimated'
                counts[source] += 1; milliseconds[source] += support
                if p['life_state'] != 'dead':
                    nondead += 1; duration_non_dead += support
                    if _point(p.get('position')):
                        positions += 1; duration_position += support
    refs = list(references)
    keys = [(r['round_uid'], r['video_ms'], r['player_uid']) for r in refs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate reference player/PTS')
    errors, by_source, excluded, missing, hits = [], defaultdict(list), 0, 0, 0
    region_hits, region_total, areas = 0, 0, []
    life_confusion = {truth: {pred: 0 for pred in ('alive', 'dead', 'unknown')} for truth in ('alive', 'dead', 'unknown')}
    truth_obs, predicted_obs, ambiguous_obs = defaultdict(set), defaultdict(set), defaultdict(set)
    for f in frames:
        for p in f['players']:
            for oid in set(p.get('observation_ids', [])):
                key = (f['round_uid'], f['video_ms'], oid)
                if p.get('identity_status') == 'assigned' and p.get('position_source') != 'group_shared':
                    predicted_obs[key].add(p['player_uid'])
                else:
                    ambiguous_obs[key].add(p['player_uid'])
    identity_keys = set()
    for r in refs:
        key = (r['round_uid'], r['video_ms'], r['player_uid'])
        p = index.get(key)
        if r.get('life_state') in life_confusion:
            life_confusion[r['life_state']][p['life_state'] if p else 'unknown'] += 1
        if r.get('observation_id') and r.get('visible'):
            okey = (r['round_uid'], r['video_ms'], r['observation_id'])
            truth_obs[okey].add(r['player_uid']); identity_keys.add(okey)
        evaluable = r.get('position_evaluable', True) and (r.get('visible') is True or r.get('truth_source') in ('synthetic_mask', 'external'))
        target = _point(r.get('position'))
        if not evaluable or target is None:
            excluded += 1; continue
        if not p or not _point(p.get('position')):
            missing += 1; continue
        error = math.dist(p['position'], target)
        errors.append(error); by_source[p.get('position_source')].append(error); hits += error <= radius
        contained = _contains(target, p.get('uncertainty'))
        if contained is not None:
            region_total += 1; region_hits += contained
            # Sum is an upper bound when polygons overlap, never presented as union area.
            area = sum(abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(poly, poly[1:]+poly[:1])))/2
                       for poly in p['uncertainty'].get('regions', []))
            areas.append(area)
    tp = sum(len(truth_obs[k] & predicted_obs[k]) for k in identity_keys)
    fp = sum(len(predicted_obs[k]-truth_obs[k]) for k in identity_keys)
    fn = sum(len(truth_obs[k]-predicted_obs[k]) for k in identity_keys)
    ratio = lambda a, b: a/b if b else None
    return {'schema_version': 'trajectory-reconstruction-evaluation-1',
            'scope': 'supplied exact-PTS references; exposed development unless separately frozen',
            'nearest_pts_matching': False, 'position_unit': 'plot_percent',
            'coverage': {'nondead_sample_cells': nondead, 'estimated_sample_cells': positions,
                         'estimate_fraction': ratio(positions, nondead), 'source_counts': dict(counts),
                         'supported_nondead_ms': duration_non_dead, 'supported_estimated_ms': duration_position,
                         'supported_estimate_fraction': ratio(duration_position, duration_non_dead),
                         'source_support_ms': dict(milliseconds), 'max_support_ms': max_support_ms,
                         'support_scope': 'next-PTS intervals capped; final frame has zero support; not accuracy'},
            'position': {'scored': len(errors), 'missing': missing, 'unscorable': excluded,
                         'p50_error': _quantile(errors, .5), 'p95_error': _quantile(errors, .95),
                         'within_radius_fraction': ratio(hits, len(errors)+missing), 'radius': radius,
                         'by_source': {s: {'scored': len(v), 'p50_error': _quantile(v, .5), 'p95_error': _quantile(v, .95)} for s, v in by_source.items()}},
            'identity': {'true_positive_relations': tp, 'false_positive_relations': fp, 'false_negative_relations': fn,
                         'precision': ratio(tp, tp+fp), 'recall': ratio(tp, tp+fn),
                         'ambiguous_relations': sum(len(ambiguous_obs[k]) for k in identity_keys),
                         'scope': 'explicit visible observation-ID relations only; absent IDs are unassessed'},
            'life_confusion': life_confusion,
            'uncertainty': {'scored': region_total, 'containment_fraction': ratio(region_hits, region_total),
                            'mean_polygon_area_upper_bound_percent2': ratio(sum(areas), len(areas)), 'calibrated': False},
            'independent_accuracy_accepted': False,
            'limitations': ['Real invisible points require explicit external reference; otherwise unscored.',
                            'Full-map regions can attain perfect containment without useful precision.',
                            'No continuous ID-switch truth or map-wall reference is inferred.']}


def synthetic_mask(bundle: dict, windows: list[dict]):
    """Hide observed UID positions in [start_ms,end_ms), returning data+truth.

    Each window requires round_uid, player_uids, start_ms and end_ms. Only
    originally assigned readable observed positions become retained truth.
    """
    masked = copy.deepcopy(bundle)
    refs, removed = [], set()
    detection_map = {(o['round_uid'], o['video_ms'], d['detection_id']): d
                     for o in bundle.get('observations', []) for d in o.get('detections', [])}
    for state in masked.get('states', []):
        if not state.get('view_valid', True):
            continue
        for p in state['players']:
            if not any(w['round_uid'] == state['round_uid'] and p['player_uid'] in w['player_uids']
                       and w['start_ms'] <= state['video_ms'] < w['end_ms'] for w in windows):
                continue
            if p.get('life_state') == 'dead' or p.get('identity_status') != 'assigned' or p.get('obs_status') != 'observed':
                continue
            point = _point(p.get('position'))
            if point is None:
                dd = [detection_map.get((state['round_uid'], state['video_ms'], did)) for did in p.get('detection_ids', [])]
                point = next((_point(d['center_plot']) for d in dd if d and _point(d.get('center_plot'))), None)
            if point is None:
                continue
            refs.append({'round_uid': state['round_uid'], 'video_ms': state['video_ms'], 'player_uid': p['player_uid'],
                         'position': point, 'visible': False, 'truth_source': 'synthetic_mask', 'life_state': p['life_state']})
            removed.update((state['round_uid'], state['video_ms'], did) for did in p.get('detection_ids', []))
            p.update(position=None, obs_status='unknown', detection_ids=[], unknown_reason='synthetic_occlusion')
    # If shared pixels were hidden, clear all users of the same detection as well.
    for state in masked.get('states', []):
        for p in state['players']:
            if any((state['round_uid'], state['video_ms'], did) in removed for did in p.get('detection_ids', [])):
                p.update(position=None, obs_status='unknown', detection_ids=[], unknown_reason='synthetic_shared_occlusion')
    for obs in masked.get('observations', []):
        obs['detections'] = [d for d in obs.get('detections', [])
                             if (obs['round_uid'], obs['video_ms'], d['detection_id']) not in removed]
    return masked, refs


def compare_reconstruction_baseline(before: dict, after: dict, references=()):
    """B0 paired comparison on exactly identical native frame/player cells.

    Missing frames/players are errors, never excluded to improve a denominator.
    Nullable view validity is counted independently from missing observations.
    Position completeness and machine agreement are not independent accuracy.
    """
    def index(bundle):
        frames, players = {}, {}
        for frame in bundle.get('frames', []):
            key = frame['round_uid'], frame['video_ms']
            if key in frames:
                raise ValueError('Duplicate baseline frame')
            frames[key] = frame
            for player in frame['players']:
                cell = (*key, player['player_uid'])
                if cell in players:
                    raise ValueError('Duplicate baseline player')
                players[cell] = player
        return frames, players

    old_frames, old_players = index(before)
    new_frames, new_players = index(after)
    if old_frames.keys() != new_frames.keys() or old_players.keys() != new_players.keys():
        raise ValueError('B0 requires identical exact-PTS frame/player denominators')

    def summary(frames, players):
        validity = Counter('valid' if f.get('view_valid') is True else 'invalid' if f.get('view_valid') is False else 'unknown' for f in frames.values())
        layers = {name: dict(Counter('true' if f.get('validity', {}).get(name) is True else 'false' if f.get('validity', {}).get(name) is False else 'unknown' for f in frames.values()))
                  for name in ('layout_valid', 'registration_valid', 'cut', 'observation_available')}
        return {'frame_validity': dict(validity), 'layers': layers,
                'position_sources': dict(Counter(p.get('position_source') or 'null' for p in players.values())),
                'nondead_cells': sum(p.get('life_state') != 'dead' for p in players.values()),
                'estimated_nondead_cells': sum(p.get('life_state') != 'dead' and _point(p.get('position')) is not None for p in players.values()),
                'identity_status': dict(Counter(p.get('identity_status', 'unknown') for p in players.values()))}

    transitions = Counter(f'{str(old_frames[k].get("view_valid")).lower()}->{str(new_frames[k].get("view_valid")).lower()}' for k in old_frames)
    refs = list(references)
    return {'schema_version': 'trajectory-reconstruction-baseline-comparison-1',
            'scope': 'Paired development engineering comparison; not independent accuracy acceptance',
            'denominators': {'exact_native_frames': len(old_frames), 'exact_player_cells': len(old_players),
                             'supplied_reference_cells': len(refs)},
            'exact_pts_identical': True, 'nearest_pts_matching': False,
            'before': summary(old_frames, old_players), 'after': summary(new_frames, new_players),
            'view_validity_transitions': dict(transitions),
            'changed_position_cells': sum(old_players[k].get('position') != new_players[k].get('position') for k in old_players),
            'changed_life_cells': sum(old_players[k].get('life_state') != new_players[k].get('life_state') for k in old_players),
            'changed_identity_cells': sum(old_players[k].get('identity_status') != new_players[k].get('identity_status') or old_players[k].get('identity_candidates') != new_players[k].get('identity_candidates') for k in old_players),
            'reference_evaluation': {'before': evaluate_reconstruction(before, refs), 'after': evaluate_reconstruction(after, refs)} if refs else None,
            'independent_accuracy_accepted': False}
