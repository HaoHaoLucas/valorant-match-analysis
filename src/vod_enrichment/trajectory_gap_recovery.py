"""Evidence-only CV Kalman / RTS gap hints on exact native source PTS.

These are uncalibrated display estimates in plot-percent, not observations or
map-navigation solutions. No labels, external replay, or generated estimates
enter parameter fitting or anchor selection. Work is linear after sorting.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np


DEFAULTS = dict(max_interpolation_ms=2000., max_extrapolation_ms=500.,
                max_speed_percent_s=18., acceleration_std_percent_s2=8.,
                observation_std_percent=.65, initial_velocity_std_percent_s=9.,
                direction_tolerance_percent=4., prior_radius_percent=8.)


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and 0 <= v <= 100 for v in value))


def _barrier(frame):
    flags = {**frame, **frame.get('validity', {})}
    return (frame.get('view_valid') is False or flags.get('cut') is True
            or flags.get('layout_valid') is False or flags.get('registration_valid') is False)


def _anchor(player):
    if not _point(player.get('position')) or player.get('identity_status', 'assigned') != 'assigned':
        return False
    source, provenance = player.get('position_source'), player.get('provenance', {})
    if source == 'observed':
        return bool(player.get('observation_ids'))
    if source == 'tracked':
        explicit_anchor = provenance.get('anchor_verified') is True
        machine_anchor = (provenance.get('machine_anchor_verified') is True
                          and bool(provenance.get('identity_machine_evidence_ids')))
        return (explicit_anchor or machine_anchor) and bool(
            provenance.get('evidence_ids') or provenance.get('evidence_id')
            or provenance.get('identity_machine_evidence_ids') or player.get('observation_ids'))
    return False


def derive_motion_parameters(clear_tracks=(), *, target_spans=None, config=None):
    """Fit robust noise from frozen, disjoint, evidence-backed clear tracks.

    Tracks require track_id, frozen=True, evidence_id and samples containing
    round_uid/video_ms/position. Track intervals may overlap neither each other
    for the same UID nor target spans in the same round. Excluded records are
    counted. No evaluation labels are accepted as a tuning source.
    """
    params = dict(DEFAULTS)
    overrides = dict(config or {})
    unknown = set(overrides) - set(DEFAULTS) - {'player_priors'}
    if unknown:
        raise ValueError('Unknown gap recovery configuration: '+', '.join(sorted(unknown)))
    params.update({k: v for k, v in overrides.items() if k in DEFAULTS})
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
           for v in params.values()):
        raise ValueError('Motion parameters must be finite positive numbers')
    # Thresholds cannot silently broaden the source taxonomy.
    if params['max_interpolation_ms'] > 2000 or params['max_extrapolation_ms'] > 500:
        raise ValueError('Gap source horizons cannot exceed 2 s / 0.5 s')
    accepted, occupied, speeds, accelerations, residuals = [], defaultdict(list), [], [], []
    rejected = Counter()
    for track in sorted(clear_tracks or (), key=lambda t: str(t.get('track_id', ''))):
        samples = track.get('samples', [])
        if track.get('frozen') is not True or not track.get('track_id') or not track.get('evidence_id') or len(samples) < 3:
            rejected['not_frozen_clear_evidence'] += 1
            continue
        if any(not _point(s.get('position')) or not isinstance(s.get('video_ms'), (int, float))
               or isinstance(s['video_ms'], bool) or not math.isfinite(s['video_ms']) or s['video_ms'] < 0
               or not s.get('round_uid') for s in samples):
            raise ValueError('Invalid clear track samples')
        samples = sorted(samples, key=lambda s: s['video_ms'])
        rid, start, end = samples[0]['round_uid'], samples[0]['video_ms'], samples[-1]['video_ms']
        key = rid, track.get('player_uid', track['track_id'])
        if any(s['round_uid'] != rid for s in samples) or any(b['video_ms'] <= a['video_ms'] for a, b in zip(samples, samples[1:])):
            raise ValueError('Clear track must be one round with unique increasing PTS')
        if (any(start <= b and end >= a for a, b in (target_spans or {}).get(rid, []))
                or any(start <= b and end >= a for a, b in occupied[key])):
            rejected['overlapping_interval'] += 1
            continue
        occupied[key].append((start, end))
        accepted.append({'track_id': track['track_id'], 'evidence_id': track['evidence_id'],
                         'sha256': hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()})
        ts = np.array([s['video_ms'] for s in samples], dtype=float)/1000
        pos = np.array([s['position'] for s in samples], dtype=float)
        dt = np.diff(ts)
        velocity = np.diff(pos, axis=0)/dt[:, None]
        speeds.extend(np.linalg.norm(velocity, axis=1).tolist())
        accelerations.extend(np.linalg.norm(np.diff(velocity, axis=0)/((dt[1:]+dt[:-1])/2)[:, None], axis=1).tolist())
        frac = dt[:-1]/(dt[:-1]+dt[1:])
        residuals.extend(np.linalg.norm(pos[1:-1]-(pos[:-2]+frac[:, None]*(pos[2:]-pos[:-2])), axis=1).tolist())
    if len(speeds) >= 20:
        derived = dict(max_speed_percent_s=float(np.clip(np.quantile(speeds, .99)*1.5, 6, 30)),
                       acceleration_std_percent_s2=float(np.clip(np.median(accelerations)*1.4826, 2, 20)),
                       observation_std_percent=float(np.clip(np.median(residuals)*1.4826, .2, 2)))
        params.update({k: v for k, v in derived.items() if k not in overrides})
        basis = 'frozen_nonoverlapping_clear_tracks'
    else:
        basis = 'explicit_conservative_fallback_insufficient_disjoint_clear_tracks'
    return {**params, 'basis': basis, 'clear_tracks': accepted, 'rejected_tracks': dict(rejected),
            'speed_samples': len(speeds), 'units': 'plot_percent_seconds',
            'tuning_labels_used': False, 'confidence_calibrated': False}


def _transition(dt, params):
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    g = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
    return f, g @ g.T * params['acceleration_std_percent_s2']**2 + np.eye(4)*1e-9


def _kalman_rts(anchors, params):
    """Filter only real anchors, then run the fixed-interval backward RTS pass."""
    n = len(anchors)
    x = np.zeros(4)
    x[:2] = anchors[0][1]
    if n > 1:
        x[2:] = (np.array(anchors[1][1])-x[:2])/((anchors[1][0]-anchors[0][0])/1000)
    r = params['observation_std_percent']**2
    p = np.diag([r, r, params['initial_velocity_std_percent_s']**2,
                 params['initial_velocity_std_percent_s']**2])
    xs, ps, xp, pp, fs = [], [], [], [], []
    for i, (t, point, _) in enumerate(anchors):
        f, q = _transition((t-anchors[i-1][0])/1000 if i else 0, params)
        x, p = f @ x, f @ p @ f.T + q
        xp.append(x.copy()); pp.append(p.copy()); fs.append(f)
        k = np.linalg.solve(p[:2, :2]+np.eye(2)*r, p[:2, :]).T
        x = x+k @ (np.asarray(point)-x[:2])
        # Joseph form retains positive covariance through long tracks.
        ikh = np.eye(4); ikh[:, :2] -= k
        p = ikh @ p @ ikh.T + r*k @ k.T
        xs.append(x.copy()); ps.append(p.copy())
    for i in range(n-2, -1, -1):
        c = np.linalg.solve(pp[i+1], fs[i+1] @ ps[i]).T
        xs[i] += c @ (xs[i+1]-xp[i+1])
        ps[i] += c @ (ps[i+1]-pp[i+1]) @ c.T
    return xs, ps


def _polygon(center, radius):
    # Clipped convex support; display extent, never a calibrated confidence band.
    x, y = center
    return [[max(0., x-radius), max(0., y-radius)],
            [min(100., x+radius), max(0., y-radius)],
            [min(100., x+radius), min(100., y+radius)],
            [max(0., x-radius), min(100., y+radius)]]


def _compatible(anchors, i, params):
    a, b = anchors[i], anchors[i+1]
    dt = (b[0]-a[0])/1000
    if math.dist(a[1], b[1]) > params['max_speed_percent_s']*dt:
        return False, 'anchor_speed_gate'
    # Compare independent endpoint predictions. Opposing branches must never
    # acquire an invented midpoint from averaging symmetric incompatible routes.
    if i > 0 and i+2 < len(anchors):
        pre, post = anchors[i-1], anchors[i+2]
        ldt, rdt = (a[0]-pre[0])/1000, (post[0]-b[0])/1000
        if ldt <= .5 and rdt <= .5:
            lv = (np.array(a[1])-pre[1])/ldt
            rv = (np.array(post[1])-b[1])/rdt
            left = np.array(a[1])+lv*dt/2
            right = np.array(b[1])-rv*dt/2
            tolerance = params['direction_tolerance_percent'] + params['acceleration_std_percent_s2']*dt*dt/4
            if np.linalg.norm(left-right) > tolerance:
                return False, 'forward_backward_disagreement'
    return True, None


def recover_trajectory_gaps(frames, *, clear_tracks=None, config=None,
                            unsupported_policy='legacy_prior'):
    """Replace estimate hints; preserve observed/tracked/group evidence verbatim.

    Frames accept native round_uid/video_ms, validity and players. Each player's
    life_segment_id changes and death/revival are hard barriers. Invalid frames
    carry only an independent prior. Unknown-life hints are conditional alive.
    Existing estimated rows are never anchors. Input records are not mutated.
    unsupported_policy='unresolved' emits null/full-map rather than a diagnostic
    prior point when there are no anchors. The legacy coordinate-complete caller
    must explicitly migrate its validation gate before selecting this mode.
    """
    if unsupported_policy not in ('legacy_prior', 'unresolved'):
        raise ValueError('Unknown unsupported position policy')
    output = copy.deepcopy(list(frames))
    by_round, seen = defaultdict(list), set()
    for frame in output:
        t, rid = frame.get('video_ms'), frame.get('round_uid')
        if not rid or isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
            raise ValueError('Native frame needs round UID and finite nonnegative PTS')
        if (rid, t) in seen:
            raise ValueError('Duplicate native round/PTS')
        seen.add((rid, t)); by_round[rid].append(frame)
        if len({p['player_uid'] for p in frame['players']}) != len(frame['players']):
            raise ValueError('Duplicate UID within frame')
    target_spans = {rid: [(min(f['video_ms'] for f in rows), max(f['video_ms'] for f in rows))]
                    for rid, rows in by_round.items()}
    params = derive_motion_parameters(clear_tracks, target_spans=target_spans, config=config)
    priors = (config or {}).get('player_priors', {})
    if any(not _point(point) for point in priors.values()):
        raise ValueError('Player prior requires finite plot-percent point')
    counts = Counter()
    # Share exact scope semantics with visual identity/tracker association.
    # Local import avoids the helper's module-level dependency on this module.
    from .trajectory_occlusion_recovery import _identity_scope_lookup
    scope = _identity_scope_lookup(output, {})
    for rows in by_round.values():
        rows.sort(key=lambda f: f['video_ms'])
        chunks, current, previous = [], {}, {}
        for frame in rows:
            present = set()
            for player in frame['players']:
                uid = player['player_uid']; present.add(uid)
                life = player.get('life_state', 'unknown')
                if life not in ('alive', 'dead', 'unknown'):
                    raise ValueError('Invalid life state')
                signature = scope(frame['round_uid'], uid, frame['video_ms'])
                blocked = signature is None
                if blocked or previous.get(uid) != signature or uid not in current:
                    current[uid] = []; chunks.append(current[uid])
                current[uid].append((frame, player))
                previous[uid] = signature
                if blocked:
                    current.pop(uid, None)
            for uid in set(current)-present:
                current.pop(uid, None); previous.pop(uid, None)
        for chunk in chunks:
            anchors = [(f['video_ms'], list(p['position']), p) for f, p in chunk
                       if scope(f['round_uid'],p['player_uid'],f['video_ms']) is not None and _anchor(p)]
            # Segment Kalman smoothing at each unsupported or inconsistent gap.
            compatible = [_compatible(anchors, i, params) for i in range(len(anchors)-1)]
            xs, ps = [], []
            start = 0
            for i in range(len(anchors)):
                if i == len(anchors)-1 or not compatible[i][0] or anchors[i+1][0]-anchors[i][0] > params['max_interpolation_ms']:
                    sx, sp = _kalman_rts(anchors[start:i+1], params)
                    xs.extend(sx); ps.extend(sp); start = i+1
            cursor = 0
            for frame, player in chunk:
                t = frame['video_ms']
                if player.get('life_state') == 'dead':
                    player.update(position=None, position_source=None, conditional_alive=False, uncertainty=None)
                    counts['dead'] += 1
                    continue
                if player.get('position_source') in ('observed', 'tracked', 'group_shared') and _point(player.get('position')):
                    counts['preserved_evidence'] += 1
                    continue
                while cursor < len(anchors) and anchors[cursor][0] < t:
                    cursor += 1
                li, ri = cursor-1, cursor
                left = anchors[li] if li >= 0 else None
                right = anchors[ri] if ri < len(anchors) else None
                nearest = li if left and (not right or t-left[0] <= right[0]-t) else ri if right else None
                source, reason, hypotheses = 'prior_only', 'no_same_segment_anchor', []
                radius = 100.
                if left and right and compatible[li][0] and right[0]-left[0] <= params['max_interpolation_ms']:
                    ratio = (t-left[0])/(right[0]-left[0])
                    point = xs[li][:2]*(1-ratio)+xs[ri][:2]*ratio
                    latent_variance = (1-ratio)*max(0., float(np.trace(ps[li][:2, :2]))) + ratio*max(0., float(np.trace(ps[ri][:2, :2])))
                    radius = max(params['observation_std_percent']*2, 2*math.sqrt(latent_variance)) + params['acceleration_std_percent_s2']*((right[0]-left[0])/2000)**2
                    source, reason = 'interpolated', 'same_life_consistent_anchor_pair'
                elif nearest is not None:
                    dt = (t-anchors[nearest][0])/1000
                    v = xs[nearest][2:]
                    speed = np.linalg.norm(v)
                    if speed > params['max_speed_percent_s']:
                        v = v*params['max_speed_percent_s']/speed
                    point = np.array(anchors[nearest][1])+v*max(-.5, min(.5, dt))
                    radius = min(100., params['prior_radius_percent']+abs(dt)*params['max_speed_percent_s'])
                    if bool(left) != bool(right) and abs(dt)*1000 <= params['max_extrapolation_ms']:
                        source, reason = 'extrapolated', 'one_sided_same_life_anchor'
                        radius = params['observation_std_percent']*2 + params['initial_velocity_std_percent_s']*abs(dt)
                    else:
                        reason = compatible[li][1] if left and right and not compatible[li][0] else 'beyond_supported_gap_horizon'
                    if left and right and not compatible[li][0]:
                        # Keep branches as independent supports and select one
                        # explicit display point; never average incompatible paths.
                        if reason == 'forward_backward_disagreement':
                            pre, post = anchors[li-1], anchors[ri+1]
                            lv = (np.array(left[1])-pre[1])/((left[0]-pre[0])/1000)
                            rv = (np.array(post[1])-right[1])/((post[0]-right[0])/1000)
                            hypotheses = [np.clip(np.array(left[1])+lv*(t-left[0])/1000, 0, 100).tolist(),
                                          np.clip(np.array(right[1])-rv*(right[0]-t)/1000, 0, 100).tolist()]
                        else:
                            hypotheses = [list(left[1]), list(right[1])]
                        radius = min(100., params['observation_std_percent']*2 + min(t-left[0], right[0]-t)/1000*params['acceleration_std_percent_s2'])
                        point = np.array(hypotheses[0 if nearest == li else 1])
                else:
                    # An independent prior is diagnostic context, never a
                    # recovered location. No anchor means no current point.
                    if unsupported_policy == 'unresolved':
                        point, source, reason = None, None, 'unresolved_no_anchor'
                    else:
                        point = np.array(priors.get(player['player_uid'], [50., 50.]))
                point = np.clip(point, 0, 100).tolist() if point is not None else None
                support = hypotheses or ([point] if point is not None else [])
                uncertainty = {'regions': [_polygon(p, radius) for p in support],
                               'radius_percent': min(100., radius), 'basis': 'kalman_rts_uncalibrated_'+reason,
                               'confidence': None}
                provenance = dict(player.get('provenance', {}))
                provenance['gap_recovery'] = dict(method='constant_velocity_kalman_rts', reason=reason,
                    anchor_pts_ms=[a[0] for a in (left, right) if a],
                    confidence_calibrated=False, estimates_used_as_anchors=False,
                    region_hypotheses=support if hypotheses else [],
                    point_is_selected_hypothesis=bool(hypotheses))
                if point is None:
                    uncertainty['regions'] = [[[0., 0.], [100., 0.], [100., 100.], [0., 100.]]]
                    provenance['gap_recovery']['diagnostic_prior_position'] = priors.get(player['player_uid'])
                    provenance['method'] = 'unresolved_no_anchor'
                    player.update(group_id=None, group_evidence_ids=[], shared_observation_id=None)
                player.update(position=point, position_source=source, uncertainty=uncertainty,
                              conditional_alive=point is not None and player.get('life_state', 'unknown') == 'unknown', provenance=provenance)
                counts[source or 'unresolved_no_anchor'] += 1
    return {'frames': output, 'parameters': params, 'diagnostics': dict(counts)}


estimate_trajectory_gaps = recover_trajectory_gaps
