"""Offline reconstruction sidecar; never mutates trajectory-2 observations.

Coordinates are plot-percent. Tracking inputs are evidence candidates, not truth.
The optional fragment solver reports its actual backend and termination status.
No map channel search or calibrated uncertainty model is claimed here.
"""
from __future__ import annotations

import bisect
import copy
import math
from collections import defaultdict


def _point(value):
    if isinstance(value, dict):
        value = [value.get('x'), value.get('y')]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 100 for v in value):
        return None
    return list(value)


def _region(basis, *, radius=None):
    # Full-map support is deliberately conservative and uncalibrated.
    return {'regions': [[[0, 0], [100, 0], [100, 100], [0, 100]]],
            'basis': basis, 'confidence': None, **({'radius_percent': radius} if radius else {})}


def _reject_rib(value):
    """Reject declared assisted evidence, without reading any external data."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('rib', 'rib_position', 'rib_player_id', 'rib_evidence') and item is not None:
                raise ValueError('video_only cannot use RIB evidence')
            _reject_rib(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_rib(item)
    elif isinstance(value, str):
        marker = value.lower().replace('-', '_')
        if marker == 'rib' or marker.startswith('rib_') or 'rib.gg' in marker:
            raise ValueError('video_only cannot use RIB evidence')


def solve_association(fragments, *, top_k=5, time_limit_s=5.0, backend='auto',
                      max_successors=3, max_gap_ms=2000):
    """Assign sparse temporal fragments to UIDs with optional CP-SAT.

    Fragment fields: fragment_id, start_ms/end_ms, candidate_uids, costs (UID
    -> finite additive cost), optional group_id/member_uids and capacity.
    start_position/end_position enable finite motion costs. Overlapping ordinary
    fragments cannot serve the same UID. Explicit groups alone have capacity>1.
    Top-K solutions are different assignment vectors, not probabilities.
    """
    if backend not in ('auto', 'cp_sat', 'greedy') or top_k < 1 or time_limit_s <= 0:
        raise ValueError('Invalid association options')
    rows = copy.deepcopy(list(fragments))
    if len({f['fragment_id'] for f in rows}) != len(rows):
        raise ValueError('Duplicate fragment_id')
    for f in rows:
        if not math.isfinite(f['start_ms']) or not math.isfinite(f['end_ms']) or f['end_ms'] < f['start_ms']:
            raise ValueError('Invalid fragment interval')
        members = f.get('member_uids', [])
        f['_uids'] = sorted(set(members or f.get('candidate_uids', [])))
        f['_capacity'] = min(len(members), f.get('capacity', len(members))) if f.get('group_id') and members else 1
        if f['_capacity'] < 1 or any(not math.isfinite(float(f.get('costs', {}).get(u, 0))) for u in f['_uids']):
            raise ValueError('Invalid capacity or cost')
    by_uid = defaultdict(list)
    for i, f in enumerate(rows):
        for uid in f['_uids']:
            by_uid[uid].append(i)
    conflicts, edges = [], []
    for uid, ids in by_uid.items():
        ids.sort(key=lambda i: rows[i]['start_ms'])
        active = []
        for i in ids:
            active = [j for j in active if rows[j]['end_ms'] >= rows[i]['start_ms']]
            conflicts.extend((j, i, uid) for j in active)
            active.append(i)
        for offset, i in enumerate(ids):
            following = [j for j in ids[offset+1:] if 0 < rows[j]['start_ms']-rows[i]['end_ms'] <= max_gap_ms]
            for j in following[:max_successors]:
                a, b = _point(rows[i].get('end_position')), _point(rows[j].get('start_position'))
                cost = min(30, math.dist(a, b)) - 5 if a and b else -1
                edges.append((i, j, uid, int(round(cost*100))))
    metadata = {'fragment_count': len(rows), 'assignment_variables': sum(len(f['_uids']) for f in rows),
                'temporal_edges': len(edges), 'overlap_constraints': len(conflicts),
                'top_k_requested': top_k, 'probabilities_calibrated': False,
                'map_channel_search_implemented': False}
    try:
        if backend == 'greedy':
            raise ImportError('greedy explicitly requested')
        from ortools.sat.python import cp_model
    except ImportError:
        chosen, occupied = defaultdict(list), defaultdict(list)
        ranked = sorted(((float(f.get('costs', {}).get(u, 0)), i, u)
                         for i, f in enumerate(rows) for u in f['_uids']))
        for cost, i, uid in ranked:
            if len(chosen[i]) >= rows[i]['_capacity']:
                continue
            if any(not (rows[i]['end_ms'] < rows[j]['start_ms'] or rows[j]['end_ms'] < rows[i]['start_ms'])
                   for j in occupied[uid]):
                continue
            chosen[i].append(uid); occupied[uid].append(i)
        return {**metadata, 'backend': 'greedy', 'status': 'fallback' if backend != 'greedy' else 'heuristic',
                'reason': 'ortools_unavailable' if backend != 'greedy' else 'explicit_greedy',
                'solutions': [{'assignments': {f['fragment_id']: chosen[i] for i, f in enumerate(rows)},
                               'objective': None, 'best_bound': None}], 'globally_optimal': False}
    model = cp_model.CpModel()
    x = {(i, u): model.new_bool_var(f'x_{i}_{u}') for i, f in enumerate(rows) for u in f['_uids']}
    objective = []
    for i, f in enumerate(rows):
        model.add(sum(x[i, u] for u in f['_uids']) <= f['_capacity'])
        for u in f['_uids']:
            # Bounded reward allows unassigned fragments while favouring evidence.
            objective.append((int(round(float(f.get('costs', {}).get(u, 0))*100))-10000)*x[i, u])
    for i, j, uid in conflicts:
        model.add(x[i, uid]+x[j, uid] <= 1)
    for i, j, uid, cost in edges:
        linked = model.new_bool_var(f'e_{i}_{j}_{uid}')
        model.add(linked <= x[i, uid]); model.add(linked <= x[j, uid])
        model.add(linked >= x[i, uid]+x[j, uid]-1)
        objective.append(cost*linked)
    model.minimize(sum(objective))
    solutions, status_name = [], 'UNKNOWN'
    import time
    deadline = time.monotonic()+time_limit_s
    for _ in range(top_k):
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            status_name = 'TIME_LIMIT'; break
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = remaining
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        status = solver.solve(model)
        status_name = solver.status_name(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        values = {key: solver.value(var) for key, var in x.items()}
        assignments = {f['fragment_id']: [u for u in f['_uids'] if values[i, u]] for i, f in enumerate(rows)}
        solutions.append({'assignments': assignments, 'objective': solver.objective_value,
                          'best_bound': solver.best_objective_bound, 'status': status_name})
        if not x:
            break
        model.add(sum((1-var) if values[key] else var for key, var in x.items()) >= 1)
    if not solutions:
        fallback = solve_association(rows, top_k=top_k, time_limit_s=time_limit_s, backend='greedy',
                                     max_successors=max_successors, max_gap_ms=max_gap_ms)
        return {**fallback, 'status': 'fallback', 'reason': 'cp_sat_'+status_name.lower(),
                'attempted_backend': 'cp_sat'}
    return {**metadata, 'backend': 'cp_sat', 'status': status_name, 'solutions': solutions,
            'globally_optimal': solutions[0]['status'] == 'OPTIMAL',
            'optimality_scope': 'finite supplied fragment association model only'}


def reconstruct_bundle(bundle: dict, *, timeline_pts_ms=None, tracking_candidates=None, config=None) -> dict:
    """Return a complete reconstruction grid without changing input evidence.

    Timeline accepts numeric PTS (assigned to containing round) or records with
    round_uid/video_ms. Candidates have round_uid, video_ms, position and either
    player_uid or explicit member_uids+group_id; optional candidate_uids invokes
    fragment association. A track_id groups samples into one fragment.
    """
    cfg = dict(config or {})
    if bundle.get('mode', 'video_only') == 'video_only':
        _reject_rib(bundle)
        _reject_rib(tracking_candidates or [])
        _reject_rib(cfg)
    states = sorted(bundle.get('states', []), key=lambda s: (s['round_uid'], s['video_ms']))
    rounds = bundle.get('rounds', {})
    if isinstance(rounds, list):
        rounds = {r['round_uid']: r for r in rounds}
    roster = copy.deepcopy(cfg.get('roster', bundle.get('roster', [])))
    if not roster:
        roster = [{'player_uid': u} for u in sorted({p['player_uid'] for s in states for p in s['players']})]
    uids = [p['player_uid'] for p in roster]
    if any({p['player_uid'] for p in s['players']} != set(uids) for s in states):
        raise ValueError('Source state UIDs differ from the reconstruction roster of ten players')
    if len(uids) != 10 or len(set(uids)) != 10:
        raise ValueError('Reconstruction requires ten unique roster UIDs')
    state_keys = [(s['round_uid'], s['video_ms']) for s in states]
    if len(set(state_keys)) != len(state_keys):
        raise ValueError('Duplicate source state round/PTS')
    by_round = defaultdict(list)
    for s in states:
        by_round[s['round_uid']].append(s)
    grid = []
    if timeline_pts_ms is None:
        grid = [(s['round_uid'], s['video_ms']) for s in states]
    else:
        for entry in timeline_pts_ms:
            if isinstance(entry, dict):
                grid.append((entry['round_uid'], entry['video_ms']))
            else:
                matches = [rid for rid, r in rounds.items()
                           if r.get('video_start_ms', -1) <= entry < r.get('video_end_ms', -1)]
                if len(matches) != 1:
                    raise ValueError('Numeric timeline PTS needs exactly one containing round')
                grid.append((matches[0], entry))
    if len(set(grid)) != len(grid) or any(not math.isfinite(t) or t < 0 for _, t in grid):
        raise ValueError('Timeline must have unique finite nonnegative round/PTS pairs')
    grid.sort(key=lambda pair: (pair[1], pair[0]))
    if len({t for _, t in grid}) != len(grid):
        raise ValueError('Source PTS must be unique across rounds')
    detections = {}
    invalid_observations = set()
    for obs in bundle.get('observations', []):
        if not obs.get('view_valid', True):
            invalid_observations.add((obs['round_uid'], obs['video_ms']))
            continue
        for d in obs.get('detections', []):
            detections[obs['round_uid'], obs['video_ms'], d['detection_id']] = d
    schema_version = cfg.get('schema_version', 'trajectory-reconstruction-1')
    validity_index = {}
    barriers = defaultdict(set)
    if schema_version == 'trajectory-reconstruction-2':
        from .trajectory_reconstruction_validity import build_native_frame_validity, round_invalid_spans
        scan = cfg.get('frame_validity', [])
        spans = round_invalid_spans(rounds)
        # Source PTS and scan barriers matter even when the output grid omits them.
        keys = set(grid).union(state_keys, ((f['round_uid'], f['video_ms']) for f in scan),
                               ((o['round_uid'], o['video_ms']) for o in bundle.get('observations', [])),
                               ((c['round_uid'], c['video_ms']) for c in tracking_candidates or []))
        layered = build_native_frame_validity(
            [dict(round_uid=r, video_ms=t) for r, t in keys], states=states, observations=bundle.get('observations', []),
            verified_spans=cfg.get('verified_spans', []), native_scan=scan, invalid_spans=spans)
        validity_index = {(f['round_uid'], f['video_ms']): f for f in layered}
        for (rid, pts), frame in validity_index.items():
            if frame['view_valid'] is False:
                barriers[rid].add(pts)
        for span in spans:
            barriers[span['round_uid']].add(span.get('start_ms', span.get('start_video_ms')))
    barriers = {rid: sorted(values) for rid, values in barriers.items()}
    anchors = defaultdict(list)
    blocked_times = defaultdict(list)
    for rid, points in barriers.items():
        for uid in uids:
            blocked_times[rid, uid].extend(points)
    round_times = {rid: [s['video_ms'] for s in ss] for rid, ss in by_round.items()}
    direct = {}
    # Recover assigned unknown-life detections even when legacy position is null.
    for s in states:
        owners = defaultdict(list)
        for p in s['players']:
            if p.get('identity_status') == 'assigned' and p['life_state'] != 'dead':
                for did in p.get('detection_ids', []):
                    owners[did].append(p['player_uid'])
        for p in s['players']:
            invalid_view = not s.get('view_valid', True) or (s['round_uid'], s['video_ms']) in invalid_observations
            if invalid_view or p['life_state'] == 'dead':
                blocked_times[s['round_uid'], p['player_uid']].append(s['video_ms'])
            if p['life_state'] == 'dead' or invalid_view:
                continue
            found = [(did, detections.get((s['round_uid'], s['video_ms'], did))) for did in p.get('detection_ids', [])]
            found = [(did, d) for did, d in found if d and _point(d.get('center_plot'))]
            pos = _point(p.get('position'))
            if p.get('identity_status') != 'assigned' or not (found or pos and p.get('obs_status') == 'observed'):
                continue
            ids = [did for did, _ in found]
            if found:
                pos = _point(found[0][1]['center_plot'])
            shared = next((did for did in ids if len(owners[did]) > 1), None)
            value = {'position': pos, 'position_source': 'group_shared' if shared else 'observed',
                     'observation_ids': sorted(set(ids)), 'provenance': {'method': 'legacy_assigned_observation'}}
            if not ids:  # Never fabricate observation evidence for an orphan position.
                continue
            if shared:
                value.update(group_id=f'legacy:{s["round_uid"]}:{s["video_ms"]}:{shared}', shared_observation_id=shared)
                value.update(identity_status='ambiguous', identity_candidates=sorted(owners[shared]))
                value['uncertainty'] = _region('shared_observation_unresolved')
            direct[s['round_uid'], s['video_ms'], p['player_uid']] = value
            if not shared and validity_index.get((s['round_uid'], s['video_ms']), {}).get('view_valid') is not False:
                anchors[s['round_uid'], p['player_uid']].append((s['video_ms'], p.get('life_segment_id'), value))
    initial = defaultdict(list)
    for anchor in cfg.get('initialization_anchors', []):
        if anchor.get('scope') == 'map_identity':
            continue  # Appearance templates do not create positions in another round.
        if (anchor.get('player_uid') not in uids or not _point(anchor.get('position'))
                or anchor.get('source') != 'human_initialization' or not anchor.get('evidence_id')
                or not isinstance(anchor.get('video_ms'), (int, float))
                or not math.isfinite(anchor['video_ms']) or anchor['video_ms'] < 0):
            raise ValueError('Invalid confirmed human initialization anchor')
        initial[anchor['round_uid'], anchor['player_uid']].append(copy.deepcopy(anchor))
    for values in initial.values():
        values.sort(key=lambda a: a['video_ms'])
    anchor_times = {key: [a[0] for a in values] for key, values in anchors.items()}
    candidates = copy.deepcopy(tracking_candidates or [])
    grouped = defaultdict(list)
    for i, c in enumerate(candidates):
        if not _point(c.get('position')):
            raise ValueError('Candidate requires finite plot-percent position')
        if not isinstance(c.get('video_ms'), (int, float)) or not math.isfinite(c['video_ms']) or c['video_ms'] < 0:
            raise ValueError('Candidate requires finite nonnegative video PTS')
        if not c.get('round_uid'):
            raise ValueError('Candidate requires round_uid')
        c.setdefault('candidate_id', f'candidate-{i}')
        claimed = c.get('anchor')
        if claimed:
            anchor_round = claimed.get('round_uid', c['round_uid'])
            anchor_time = claimed.get('video_ms')
            if anchor_round != c['round_uid']:
                raise ValueError('Tracking anchor must belong to the candidate round')
            if claimed.get('source') == 'human_initialization':
                claimed_members = c.get('member_uids', []) if c.get('group_id') else [c.get('player_uid')]
                valid = any(a['video_ms'] == anchor_time and a['evidence_id'] == claimed.get('evidence_id')
                            and (not any(claimed_members) or a['player_uid'] in claimed_members)
                            and (not claimed.get('player_uid') or a['player_uid'] == claimed['player_uid'])
                            for (rid, _), aa in initial.items() if rid == anchor_round for a in aa)
            else:
                oid = claimed.get('observation_id', claimed.get('detection_id'))
                valid = (anchor_round, anchor_time, oid) in detections
                if valid and c.get('player_uid'):
                    value = direct.get((anchor_round, anchor_time, c['player_uid']), {})
                    valid = oid in value.get('observation_ids', [])
            if not valid:
                raise ValueError('Tracking anchor is not supported by supplied evidence')
        pts, rid = c['video_ms'], c['round_uid']
        cut_times = barriers.get(rid, [])
        invalid = validity_index.get((rid, pts), {}).get('view_valid') is False
        if claimed and cut_times:
            left, right = sorted((pts, anchor_time))
            invalid |= bisect.bisect_left(cut_times, left) < bisect.bisect_right(cut_times, right)
        if invalid:
            c.update(usable_for_position=False, rejection_reason='native_cut_or_invalid_layout')
        if c.get('usable_for_position', True) and not c.get('player_uid') and not (c.get('group_id') and c.get('member_uids')):
            grouped[c['round_uid'], c.get('track_id', c['candidate_id'])].append(c)
    fragments = []
    fragment_ids = {}
    for track, samples in grouped.items():
        samples.sort(key=lambda c: c['video_ms'])
        fragment_id = f'fragment-{len(fragment_ids)}'
        fragment_ids[track] = fragment_id
        candidate_uids = sorted(set.intersection(*(set(c.get('candidate_uids', [])) for c in samples)))
        fragments.append({'fragment_id': fragment_id, 'start_ms': samples[0]['video_ms'], 'end_ms': samples[-1]['video_ms'],
                          'candidate_uids': candidate_uids, 'start_position': samples[0]['position'],
                          'end_position': samples[-1]['position'], 'costs': samples[0].get('costs', {})})
    association = solve_association(fragments, top_k=cfg.get('top_k', 5),
                                    time_limit_s=cfg.get('association_time_limit_s', 5),
                                    backend=cfg.get('association_backend', 'auto')) if fragments else {
                                        'backend': 'none', 'status': 'not_requested', 'solutions': [], 'globally_optimal': False}
    assignments = association['solutions'][0]['assignments'] if association['solutions'] else {}
    candidate_at = defaultdict(list)
    rejected_at = defaultdict(list)
    for c in candidates:
        members = c.get('member_uids') if c.get('group_id') else None
        members = members or ([c['player_uid']] if c.get('player_uid') else c.get('candidate_uids', []) if not c.get('usable_for_position', True) else assignments.get(
            fragment_ids.get((c['round_uid'], c.get('track_id', c['candidate_id']))), []))
        for uid in set(members):
            if uid not in uids:
                raise ValueError('Candidate contains UID outside roster')
            if not c.get('usable_for_position', True):
                rejected_at[c['round_uid'], c['video_ms'], uid].append({
                    'candidate_id': c['candidate_id'], 'track_id': c.get('track_id'),
                    'reason': c.get('rejection_reason', 'tracking_quality_gate'),
                    'evidence_id': c.get('evidence_id'), 'provenance': copy.deepcopy(c.get('provenance', {}))})
            else:
                candidate_at[c['round_uid'], c['video_ms'], uid].append(c)
    frames, last_known = [], {}
    for values in blocked_times.values():
        values.sort()
    interpolation_ms = cfg.get('max_interpolation_ms', 2000)
    for rid, pts in grid:
        ss = by_round[rid]
        times = round_times.get(rid, [])
        idx = bisect.bisect_right(times, pts)-1
        prev = ss[idx] if idx >= 0 else None
        nxt = ss[idx+1] if idx+1 < len(ss) else None
        context = prev if prev and prev['video_ms'] == pts else None
        frame = {'frame_id': f'{rid}:{pts}', 'round_uid': rid, 'video_ms': pts,
                 'action_ms': context.get('action_ms') if context else None,
                 'view_valid': bool(context and context.get('view_valid') and (rid, pts) not in invalid_observations), 'players': []}
        if schema_version == 'trajectory-reconstruction-2':
            native_validity = validity_index[rid, pts]
            frame.update(view_valid=native_validity['view_valid'], validity=native_validity['validity'])
        for uid in uids:
            pprev = next((p for p in (prev or {}).get('players', []) if p['player_uid'] == uid), {})
            pnext = next((p for p in (nxt or {}).get('players', []) if p['player_uid'] == uid), {})
            life = pprev.get('life_state', 'unknown') if context else 'unknown'
            if not context and pprev.get('life_state') == 'dead':
                life = 'dead'
            elif not context and pprev.get('life_state') == pnext.get('life_state') == 'alive' and pprev.get('life_segment_id') == pnext.get('life_segment_id'):
                life = 'alive'
            out = {'player_uid': uid, 'life_state': life, 'life_segment_id': pprev.get('life_segment_id'),
                   'position': None, 'position_source': None, 'conditional_alive': life == 'unknown',
                   'observation_ids': [], 'last_known': copy.deepcopy(last_known.get((rid, uid))),
                   'uncertainty': None, 'provenance': {}, 'revision': 1}
            out.update(identity_status=pprev.get('identity_status', 'unassigned'), identity_candidates=[])
            rejections = rejected_at.get((rid, pts, uid), [])
            # History is evidence based even if the output grid omits an anchor PTS.
            history = anchors[rid, uid]
            history_index = bisect.bisect_right(anchor_times.get((rid, uid), []), pts)-1
            if history_index >= 0 and (out['last_known'] is None or history[history_index][0] > out['last_known']['video_ms']):
                a = history[history_index]
                out['last_known'] = {'video_ms': a[0], 'position': list(a[2]['position']),
                                     'position_source': a[2]['position_source'], 'life_segment_id': a[1],
                                     'observation_ids': a[2]['observation_ids']}
            if life == 'dead':
                if rejections:
                    out['provenance']['tracking_rejections'] = rejections
                frame['players'].append(out); continue
            value = direct.get((rid, pts, uid))
            if schema_version == 'trajectory-reconstruction-2' and frame['view_valid'] is False:
                value = None
            if value:
                out.update(copy.deepcopy(value))
            elif candidate_at.get((rid, pts, uid)):
                # Duplicated evidence IDs do not accumulate weight. Stable ranking only.
                cs = {c.get('evidence_id', c['candidate_id']): c for c in candidate_at[rid, pts, uid]}
                c = sorted(cs.values(), key=lambda c: (float(c.get('cost', 0)), c['candidate_id']))[0]
                shared = bool(c.get('group_id') and len(c.get('member_uids', [])) > 1)
                out.update(position=list(c['position']), position_source='group_shared' if shared else 'tracked',
                           provenance={**copy.deepcopy(c.get('provenance', {})),
                                       'method': c.get('method', 'external_tracking_candidate'),
                                       'candidate_id': c['candidate_id'], 'evidence_ids': sorted(cs),
                                       'anchor_verified': bool(c.get('anchor')),
                                       'confidence_calibrated': False})
                if c.get('anchor') is not None:
                    out['provenance']['anchor'] = copy.deepcopy(c['anchor'])
                if shared:
                    out.update(group_id=c['group_id'], shared_observation_id=c.get('evidence_id', c['candidate_id']))
                    out.update(identity_status='ambiguous', identity_candidates=sorted(set(c['member_uids'])))
                out['uncertainty'] = _region('tracking_uncertainty_uncalibrated')
            else:
                aa = anchors[rid, uid]
                at = anchor_times.get((rid, uid), [])
                ai = bisect.bisect_left(at, pts)
                left, right = (aa[ai-1] if ai else None), (aa[ai] if ai < len(aa) else None)
                bt = blocked_times[rid, uid]
                bi = bisect.bisect_right(bt, left[0] if left else pts)
                blocked = bi < len(bt) and bt[bi] < (right[0] if right else pts)
                if left and right and right[0]-left[0] <= interpolation_ms and left[1] == right[1] and not blocked:
                    ratio = (pts-left[0])/(right[0]-left[0])
                    out.update(position=[a+(b-a)*ratio for a, b in zip(left[2]['position'], right[2]['position'])],
                               position_source='interpolated',
                               provenance={'method': 'linear_real_observation_anchors', 'anchor_pts_ms': [left[0], right[0]],
                                           'evidence_ids': sorted(set(left[2]['observation_ids']+right[2]['observation_ids']))},
                               uncertainty=_region('interpolation_uncalibrated'))
                else:
                    prior = _point(cfg.get('player_priors', {}).get(uid))
                    nearest = min(aa, key=lambda a: abs(a[0]-pts)) if aa else None
                    confirmed = [a for a in initial[rid, uid] if a['video_ms'] <= pts]
                    init = confirmed[-1] if confirmed else None
                    prior = prior or (list(nearest[2]['position']) if nearest else list(init['position']) if init else [50.0, 50.0])
                    out.update(position=prior, position_source='prior_only', uncertainty=_region('full_map_uninformative'),
                               provenance={'method': 'configured_prior' if uid in cfg.get('player_priors', {}) else 'nearest_observation_prior' if nearest else 'human_initialization' if init else 'map_center_prior',
                                           'reason': 'no_supported_interpolation', 'confidence_calibrated': False})
                    if init and not nearest and uid not in cfg.get('player_priors', {}):
                        out['provenance']['anchor'] = copy.deepcopy(init)
            if rejections:
                out['provenance']['tracking_rejections'] = rejections
            if out['position_source'] in ('observed', 'tracked'):
                last_known[rid, uid] = {'position': list(out['position']), 'video_ms': pts,
                                        'position_source': out['position_source']}
            frame['players'].append(out)
        frames.append(frame)
    return {'schema_version': schema_version, 'mode': bundle.get('mode', 'video_only'),
            'run_id': cfg.get('run_id', 'reconstruction-baseline'), 'map_uid': cfg.get('map_uid', bundle.get('map_uid', 'unknown')),
            'asset_id': cfg.get('asset_id', bundle.get('asset_id') or next(iter(rounds.values()), {}).get('asset_id', 'unknown')),
            'roster': roster, 'frames': frames, 'revision': 1,
            'observations': copy.deepcopy(bundle.get('observations', [])),
            'route_hud': copy.deepcopy(bundle.get('route_hud', [])),
            'provenance': {'algorithm': 'reconstruction-baseline-1', 'source_schema': bundle.get('schema_version'),
                           'source_sampling': cfg.get('source_sampling', 'supplied_native_pts' if timeline_pts_ms is not None else 'legacy_state_pts'),
                           'association': association, 'map_channel_search_implemented': False,
                           'rejected_tracking_candidates': sum(not c.get('usable_for_position', True) for c in candidates),
                           'uncertainty_calibrated': False, 'global_position_optimum_claimed': False}}
