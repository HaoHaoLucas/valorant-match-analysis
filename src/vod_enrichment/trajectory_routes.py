"""Resolve native player paths from frozen reconstruction and round-local appearance."""
from __future__ import annotations

import bisect
from collections import defaultdict
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_continuity import choose, preserved_evidence, reconcile
from .trajectory_route_overlap import refine
from .trajectory_route_roster import follow_terminal_groups, propose
from .trajectory_route_surface import apply_detour, constrain_matches


# Distances are in the repository's 0..100 plot space, times are source PTS in ms.
# A normal-motion envelope applies between independently verified displacements.
SPEED = .018
MAX_NATIVE_GAP = 300.
SHORT_GAP = 2000.
# Maximum interval between supporting measurements for native portrait motion.
NATIVE_SUPPORT_GAP = 650.


def _direct_or_tracked(p):
    return (named_root(p) or p.get('position') is not None and
            (p.get('provenance', {}).get('human_confirmed') is True or
             p.get('identity_status') == 'assigned' and p.get('position_source') == 'tracked'))


def _intervals(frames, states, transitions=()):
    """Split at cuts, missing native time, death and changes between known lives."""
    start = None
    segment = None
    dead = False
    for i, (f, p) in enumerate(zip(frames, states)):
        life = p['life_state']
        current = p.get('life_segment_id')
        new_life = current is not None and segment is not None and current != segment
        if life == 'dead':
            dead = True
        elif life == 'alive' or new_life:
            dead = False
        eligible = valid(f) and not dead
        split = (new_life or i in transitions or p.get('break_before') or
                 (i > 0 and f['video_ms'] - frames[i-1]['video_ms'] > MAX_NATIVE_GAP))
        if start is not None and (not eligible or split):
            yield start, i
            start = None
        if eligible and start is None:
            start = i
        if current is not None:
            segment = current
    if start is not None:
        yield start, len(frames)


def _exclusive_players(players):
    """A detector resource cannot be direct evidence of two named centers."""
    uses = defaultdict(set)
    for i,p in enumerate(players):
        if _direct_or_tracked(p):
            for oid in p.get('observation_ids', []):
                uses[oid].add(i)
    groups = []
    for ids in uses.values():
        if len(ids) < 2:
            continue
        intersecting = [g for g in groups if g & ids]
        groups = [g for g in groups if not g & ids]
        groups.append(set(ids).union(*intersecting))
    result = list(players)
    for group in groups:
        indices = sorted(group)
        members = sorted(players[i]['player_uid'] for i in indices)
        resources = sorted(oid for oid,ids in uses.items() if len(ids)>1 and ids & group)
        xy = [sum(players[i]['position'][k] for i in indices)/len(indices) for k in (0,1)]
        for i in indices:
            result[i] = dict(players[i], position=xy, position_source='group_shared', identity_status='ambiguous',
                             identity_candidates=members, group_evidence_ids=resources, observation_ids=[],
                             group_id='shared-input:'+','.join(members), shared_observation_id=resources[0],
                             uncertainty={'basis':'shared_input_detection','radius_percent':
                                          2.+max(math.dist(xy,players[j]['position']) for j in indices)},
                             provenance={}, method='shared_input_detection')
    return result


def _base(p):
    keys = ('player_uid', 'position', 'position_source', 'identity_status', 'identity_candidates',
            'life_state', 'life_segment_id', 'conditional_alive', 'group_id', 'group_evidence_ids',
            'shared_observation_id', 'observation_ids', 'uncertainty')
    state = {k: p[k] for k in keys if k in p}
    state['conditional_alive'] = p['life_state'] == 'unknown' and p.get('position') is not None
    state['method'] = p.get('method') if p.get('method') == 'shared_input_detection' else 'input_reconstruction'
    if p.get('life_source') == 'named_opponent_killfeed':
        state.update(method=p['life_source'], life_source=p['life_source'],
                     life_before_feed=p['life_before_feed'], killfeed_video_ms=p['killfeed_video_ms'], break_before=True)
    return state


def _support(t, state):
    return dict(video_ms=t, source=state['position_source'])


def _estimate(state, xy, source, method, radius, supports, *, assigned=False):
    # Retain historical group evidence in the immutable input, not as a new
    # observation of an individual. Keep candidate members on ambiguous paths.
    state.update(position=list(xy), position_source=source, method=method,
                 conditional_alive=state['life_state'] == 'unknown',
                 identity_status='assigned' if assigned else 'ambiguous',
                 observation_ids=[], shared_observation_id=None, group_evidence_ids=[],
                 group_id=None, support=supports,
                 uncertainty=dict(radius_percent=min(radius, 100.), confidence=None,
                                  basis=method, full_map=radius >= 100.))
    if assigned:
        state['identity_candidates'] = []


def _accept_tracklets(times, points, start, stop):
    """Reject isolated appearances, including repeated points across a cut/death."""
    def supported(track):
        return (len(track) >= 3 and times[track[-1]]-times[track[0]] >= 125
                or len(track) >= 2 and all(points[i].get('short_native_island') for i in track))

    current = []
    for i in range(start, stop):
        if i not in points:
            continue
        if current:
            last = current[-1]
            elapsed = times[i] - times[last]
            before = set(points[last].get('candidates', []))
            after = set(points[i].get('candidates', []))
            same_crowd = before == after or (points[i].get('membership_prior') and len(before & after) >= 2)
            changed_clump = (points[i].get('membership_prior') != points[last].get('membership_prior') or not same_crowd)
            limit = 260.
            if 'residual_portrait' in points[i] and 'residual_portrait' in points[last]:
                # Permit one missed detector sample within this valid life segment.
                cadence = points[i]['residual_portrait'].get('detector_cadence_ms', 0.)
                limit = max(limit, min(500., 2.1 * cadence))
            if elapsed > limit or changed_clump or math.dist(points[i]['position'], points[last]['position']) > 1. + SPEED*elapsed:
                if supported(current):
                    yield from current
                current = []
        current.append(i)
    if supported(current):
        yield from current


def _visual_matches(frames, originals, appearance):
    by_time = {f['video_ms']: i for i, f in enumerate(frames)}
    result = {uid: {} for uid in originals}
    for f in appearance['frames']:
        i = by_time[f['video_ms']]
        for uid, m in f['matches'].items():
            if uid not in originals:
                raise ValueError('Appearance identity outside the source roster')
            # A search match cannot take over an observed or tracked neighbor.
            if any(other != uid and _direct_or_tracked(states[i])
                   and math.dist(states[i]['position'], m['position']) < 1.25
                   for other, states in originals.items()):
                continue
            own = originals[uid][i]
            if (_direct_or_tracked(own) and math.dist(own['position'], m['position']) > 1.5):
                continue
            result[uid][i] = m
    return result


def _mix(a, b, weight):
    return [x + (y-x)*weight for x, y in zip(a, b)]


def _group_knots(times, states, lo, hi, left, right):
    """Keep coherent shared motion with reachable entry or exit evidence.

    Short brackets can locate the individual between two resolved samples.
    Long overlaps may turn corners. Preserve stable runs of actual shared
    representatives when a nearby individual anchor supports the join.
    """
    short = left is not None and right is not None and times[right]-times[left] <= SHORT_GAP
    kept = []
    i = lo
    while i < hi:
        p = states[i]
        if (p.get('position_source') != 'group_shared' or not p.get('group_id')
                or not (p.get('shared_observation_id') or p.get('group_evidence_ids'))):
            i += 1
            continue
        j = i+1
        while j < hi:
            q = states[j]
            if (q.get('position_source') != 'group_shared' or q.get('group_id') != p['group_id']
                    or not (q.get('shared_observation_id') or q.get('group_evidence_ids'))
                    or math.dist(q['position'], states[j-1]['position']) > .5 + SPEED*(times[j]-times[j-1])):
                break
            j += 1
        if times[j-1]-times[i] >= 180:
            for a, b in ((left, i), (right, j-1)):
                if a is None:
                    continue
                dt = abs(times[a]-times[b])
                if dt <= SHORT_GAP and math.dist(states[a]['position'], states[b]['position']) <= 1.5 + .009*dt:
                    if short:
                        for k in range(i, j):
                            weight = (times[k]-times[left])/(times[right]-times[left])
                            path = _mix(states[left]['position'], states[right]['position'], weight)
                            if math.dist(path, states[k]['position']) <= 1.5:
                                kept.append(k)
                    else:
                        kept.extend(range(i, j))
                    break
        i = j
    return kept


def _fill(times, states, i, a, b):
    t = times[i]
    left, right = (states[a] if a is not None else None), (states[b] if b is not None else None)
    source, method, assigned = 'prior_only', 'one_sided_visual_prior', False
    if a is not None and b is not None:
        duration = times[b] - times[a]
        nearest = min(t-times[a], times[b]-t)
        distance = math.dist(left['position'], right['position'])
        if distance <= 1. + SPEED * duration:
            xy = _mix(left['position'], right['position'], (t-times[a])/duration)
            source = 'interpolated' if duration <= SHORT_GAP else 'prior_only'
            method = 'bracketed_motion' if duration <= SHORT_GAP else 'long_gap_visual_prior'
            assigned = (source == 'interpolated' and left['identity_status'] == right['identity_status'] == 'assigned'
                        and states[i].get('identity_status') != 'ambiguous'
                        and states[i].get('position_source') != 'group_shared')
            support = [_support(times[a], left), _support(times[b], right)]
        else:
            # The instant of a fast displacement is unknown. Keep the two sides
            # disconnected instead of depicting a traversal between the anchors.
            k = a if t-times[a] <= times[b]-t else b
            xy = states[k]['position']
            method = 'unresolved_displacement'
            support = [_support(times[k], states[k])]
    else:
        k = a if a is not None else b
        nearest = abs(t-times[k])
        xy = states[k]['position']
        support = [_support(times[k], states[k])]
        if nearest <= 300:
            source, method = 'extrapolated', 'short_visual_hold'
    radius = 1.5 + SPEED*nearest
    if method == 'unresolved_displacement':
        radius = max(radius, distance)
    elif method == 'long_gap_visual_prior':
        radius = max(radius, math.dist(xy, left['position']) + 1.5 if t-times[a] <= times[b]-t
                     else math.dist(xy, right['position']) + 1.5)
    parents = [p for p in (left, right) if p is not None]
    if any(p['position_source'] in ('prior_only', 'extrapolated') for p in parents):
        source, method, assigned = 'prior_only', 'inferred_prior_path', False
        radius = max(radius, *(float((p.get('uncertainty') or {}).get('radius_percent') or 0) for p in parents))
    candidates = set(states[i].get('identity_candidates') or [])
    for parent in parents:
        candidates.update(parent.get('identity_candidates') or [])
    _estimate(states[i], xy, source, method, radius, support, assigned=assigned)
    if not assigned:
        states[i]['identity_candidates'] = sorted(candidates)


def _contradicted_roots(times, originals, residual, start, stop):
    """Require a supported detector path on both sides of a physically incompatible root."""
    contradicted = {}
    portraits = {i: v for i, v in (residual or {}).items() if 'residual_portrait' in v}
    if not portraits:
        return contradicted
    witnesses = list(_accept_tracklets(times, portraits, start, stop))
    for i in range(start, stop):
        p = originals[i]
        if not named_root(p) or p.get('provenance', {}).get('human_confirmed'):
            continue
        j = bisect.bisect_left(witnesses, i)
        if not 0 < j < len(witnesses):
            continue
        a, b = witnesses[j-1:j+1]
        if (max(times[i]-times[a], times[b]-times[i]) <= 500
                and math.dist(portraits[a]['position'], portraits[b]['position']) <= SPEED * (times[b]-times[a]) + 1.
                and all(math.dist(p['position'], portraits[k]['position'])
                        > SPEED * abs(times[k]-times[i]) + 2. for k in (a, b))):
            contradicted[i] = [portraits[k]['residual_portrait']['detection_id'] for k in (a, b)]
    return contradicted


def store_native_measurement(state, xy, row):
    direct = row.get('detection_id')
    method = 'native_portrait_detection' if direct else 'two_endpoint_pixel_match'
    support = dict(video_ms=row['video_ms'], source=method, observation_ids=row['witness_ids'],
                   similarity=row['similarity'])
    _estimate(state, xy, 'observed' if direct else 'tracked', method, 1., [support], assigned=True)
    state['observation_ids'] = [direct] if direct else []


def _native_anchors(times, states, centers, start, stop, surface):
    """Require repeated independently identified centers before initializing an empty life span."""
    if not centers or any(states[i].get('position') is not None for i in range(start, stop)):
        return []
    candidates = sorted(i for i, row in centers.items() if start <= i < stop
                        and (surface is None or surface.distance_at(row['position']) <= 1.5))
    anchors = set()
    for a, b in zip(candidates, candidates[1:]):
        dt = times[b] - times[a]
        if (0 < dt <= NATIVE_SUPPORT_GAP and centers[a]['detection_id'] != centers[b]['detection_id']
                and math.dist(centers[a]['position'], centers[b]['position']) <= SPEED * dt):
            anchors.update((a, b))
    anchors = sorted(anchors)
    if any(math.dist(centers[a]['position'], centers[b]['position']) > SPEED * (times[b] - times[a])
           for a, b in zip(anchors, anchors[1:])):
        return []
    for i in anchors:
        store_native_measurement(states[i], centers[i]['position'], centers[i])
    return anchors


def _recover_segment(times, originals, states, points, start, stop, residual=None, surface=None, flow=None, portal_points=None, *, native_centers=None):
    contradicted = _contradicted_roots(times, originals, residual, start, stop)
    rejected_ids = {key for i in contradicted for key in originals[i]['observation_ids']}
    for i in _accept_tracklets(times, points, start, stop):
        p = originals[i]
        if _direct_or_tracked(p):
            continue
        m = points[i]
        method = 'reacquired_portrait_fragment' if m.get('fragment') else 'reacquired_portrait'
        _estimate(states[i], m['position'], 'tracked', method, 1.5,
                  [dict(video_ms=times[i], exemplar=m['exemplar'])], assigned=True)
    if flow:
        flow = {i: m for i, m in flow.items() if start <= i < stop and
                all(times[start] <= seed <= times[stop-1] for seed in m['seed_pts_ms'])}
        for i in _accept_tracklets(times, flow, start, stop):
            if rejected_ids.intersection(flow[i]['observation_ids']):
                continue
            if _direct_or_tracked(originals[i]) or states[i]['method'].startswith('reacquired_portrait'):
                continue
            match = flow[i]
            both = match['bidirectional']
            group = originals[i].get('position_source') == 'group_shared'
            method = 'bidirectional_native_flow' if both else 'one_sided_native_flow'
            _estimate(states[i], match['position'], 'group_shared' if group else 'tracked', method,
                      1.8 if both else 3., [dict(observation_ids=match['observation_ids'], video_ms=match['seed_pts_ms'])])
            if group:
                for key in ('group_id','group_evidence_ids','shared_observation_id'):
                    states[i][key] = originals[i].get(key)
    if residual:
        for i in _accept_tracklets(times, residual, start, stop):
            if _direct_or_tracked(originals[i]) or states[i]['method'].startswith('reacquired_portrait'):
                continue
            if states[i]['method'].endswith('native_flow'):
                continue
            match = residual[i]
            multiple = len(match['candidates']) > 1 or len(match['ids']) > 1
            prior = match.get('membership_prior', False)
            source = 'prior_only' if prior else 'group_shared' if multiple else 'tracked'
            method = 'possible_hidden_teammate' if prior else 'remaining_team_centers'
            if 'residual_portrait' in match:
                method = 'roster_supported_portrait'
                support = match['residual_portrait']
                if support.get('kind') == 'temporal_portrait':
                    method = 'repeated_detector_portrait'
            else:
                support = dict(video_ms=times[i], detections=match['ids'], accounted_teammates=match['accounted'])
            _estimate(states[i], match['position'], source, method, match['radius'], [support])
            states[i]['identity_candidates'] = match['candidates']
            if multiple and not prior:
                states[i].update(group_id='residual:'+match['ids'][0], group_evidence_ids=match['ids'])
    for i,sample in (portal_points or {}).items():
        if start <= i < stop and not _direct_or_tracked(originals[i]):
            _estimate(states[i], sample['position'], 'tracked', 'portal_portrait_support', 2.,
                      [dict(video_ms=times[i], observation_ids=sample['observation_ids'], event=sample['event'])])
    anchors = [i for i in range(start, stop) if _direct_or_tracked(originals[i])
               or states[i]['method'] == 'portal_portrait_support'
               or states[i]['method'].endswith('native_flow')
               or states[i]['method'] in ('reacquired_portrait', 'reacquired_portrait_fragment', 'remaining_team_centers', 'roster_supported_portrait', 'repeated_detector_portrait', 'possible_hidden_teammate')]
    if contradicted:
        for i, detections in contradicted.items():
            states[i]['prior_to_motion_review'] = preserved_evidence(states[i])
            states[i]['contradictory_detection_ids'] = detections
        anchors = [i for i in anchors if i not in contradicted]
    if not anchors:
        anchors = [] if contradicted else _native_anchors(times, states, native_centers, start, stop, surface)
        if not anchors:
            return
        # Extrapolate only locally when this span was initialized exclusively by the gallery.
        start = bisect.bisect_left(times, times[anchors[0]] - SHORT_GAP, start, anchors[0])
        stop = bisect.bisect_right(times, times[anchors[-1]] + SHORT_GAP, anchors[-1], stop)
    # Reject incompatible measurements before interpolating. Otherwise thousands
    # of estimated descendants can keep pulling the route toward a rejected icon.
    accepted = choose(times, states, originals, anchors, SPEED)
    for i in set(anchors).difference(accepted):
        states[i]['prior_to_motion_review'] = preserved_evidence(states[i])
    anchors = accepted
    for left, right in zip([None, *anchors], [*anchors, None]):
        lo = left+1 if left is not None else start
        hi = right if right is not None else stop
        if lo >= hi:
            continue
        shared = _group_knots(times, states, lo, hi, left, right)
        # Without enough evidence to connect a long shared passage, preserve its
        # group hypothesis, but do not let an isolated group jump become a knot.
        for i in shared:
            states[i].update(method='supported_shared_passage', identity_status='ambiguous')
        knots = ([left] if left is not None else []) + shared + ([right] if right is not None else [])
        for i in range(lo, hi):
            if states[i]['method'] == 'supported_shared_passage':
                continue
            idx = bisect.bisect_left(knots, i)
            a = knots[idx-1] if idx else None
            b = knots[idx] if idx < len(knots) else None
            _fill(times, states, i, a, b)
        for a, b in zip(knots, knots[1:]):
            apply_detour(surface, times, states, a, b, SPEED)


def _check_bundle(bundle):
    roster = [p['player_uid'] for p in bundle['roster']]
    if len(roster) != 10 or len(set(roster)) != 10 or bundle.get('coordinate_space') != 'plot_percent':
        raise ValueError('Ten unique roster players and plot_percent coordinates required')
    if bundle.get('mode') not in ('video_only', 'rib_assisted'):
        raise ValueError('Explicit source input mode required')
    frames = bundle['frames']
    if not frames or len({f['round_uid'] for f in frames}) != 1:
        raise ValueError('Select exactly one nonempty video round')
    last = -1
    for f in frames:
        t = f['video_ms']
        if not math.isfinite(t) or t <= last or t < 0:
            raise ValueError('Strictly increasing native PTS required')
        last = t
        if len(f['players']) != 10 or {p['player_uid'] for p in f['players']} != set(roster):
            raise ValueError('Frame roster differs from source roster')
        for p in f['players']:
            xy = p.get('position')
            if (p['life_state'] not in ('alive', 'unknown', 'dead')
                    or (p.get('position_source') is None) != (xy is None)
                    or xy is not None and (p['life_state'] == 'dead' or len(xy) != 2
                                           or not all(math.isfinite(x) and 0 <= x <= 100 for x in xy))):
                raise ValueError('Invalid source position or life state')
    return roster


def transition_indices(bundle, events):
    frames = bundle['frames']
    by_pts = {f['video_ms']: i for i, f in enumerate(frames)}
    by_player = {p['player_uid']: {} for p in bundle['roster']}
    for e in events:
        uid = e['player_uid']
        i = by_pts.get(e['video_ms'])
        if (uid not in by_player or i is None or i == 0 or i in by_player[uid]
                or e.get('round_uid') != frames[i]['round_uid'] or e.get('asset_id') != bundle['asset_id']
                or e.get('previous_video_ms') != frames[i-1]['video_ms']
                or e.get('kind') not in ('ability_displacement', 'map_teleporter')
                or e.get('verified') is not True or not str(e.get('evidence_id') or '').strip()):
            raise ValueError('A movement exception requires verified, adjacent, player-specific video evidence')
        pair = frames[i-1:i+1]
        states = [next(p for p in f['players'] if p['player_uid'] == uid) for f in pair]
        if (not all(valid(f) for f in pair) or pair[1]['video_ms']-pair[0]['video_ms'] > MAX_NATIVE_GAP
                or any(p['life_state'] == 'dead' for p in states)
                or len({p.get('life_segment_id') for p in states if p.get('life_segment_id')}) > 1
                or not e.get('ability' if e['kind'] == 'ability_displacement' else 'portal')
                or e.get('source') not in ('named_hud_ring_change_and_native_icon_relocation',
                                           'named_hud_charge_and_native_icon_relocation',
                                           'named_phoenix_badge_and_native_icon_relocation',
                                           'registered_portal_and_native_icon_relocation', 'reviewed_video')
                or (e['source'] == 'registered_portal_and_native_icon_relocation' and e['kind'] != 'map_teleporter')
                or (e['source'].startswith('named_hud') and e['kind'] != 'ability_displacement')
                or (e['source'] == 'named_phoenix_badge_and_native_icon_relocation'
                    and (e['kind'] != 'ability_displacement' or e.get('ability') != 'run-it-back'
                         or not any(p['player_uid'] == uid and p.get('agent') == 'phoenix' for p in bundle['roster'])))
                or e['source'] == 'reviewed_video' and not e.get('human_confirmed')):
            raise ValueError('Movement exceptions must identify the skill or portal and its live video evidence')
        by_player[uid][i] = e
    return by_player


def recover(bundle, appearance, *, centers=None, events=(), surface=None, flow=(), native_centers=None):
    roster = _check_bundle(bundle)
    frames = bundle['frames']
    times = [f['video_ms'] for f in frames]
    originals = {uid: [] for uid in roster}
    for f in frames:
        for p in _exclusive_players(f['players']):
            originals[p['player_uid']].append(p)
    matches = _visual_matches(frames, originals, constrain_matches(appearance, surface))
    motion = {u:{} for u in roster}
    if flow:
        index = {t:i for i,t in enumerate(times)}
        for row in flow:
            for uid, match in row['matches'].items():
                motion[uid][index[row['video_ms']]] = match
    transitions = transition_indices(bundle, events)
    portal_points = {u:{} for u in roster}
    by_time = {t:i for i,t in enumerate(times)}
    native_by_player = defaultdict(dict)
    for (t, uid), row in (native_centers or {}).items():
        native_by_player[uid][by_time[t]] = row
    for uid,displacements in transitions.items():
        for event in displacements.values():
            if event.get('source') != 'registered_portal_and_native_icon_relocation':
                continue
            for sample in event.get('position_evidence',[]):
                i = by_time[sample['video_ms']]
                portal_points[uid][i] = dict(sample,event=event['evidence_id'])
    scopes = {uid: list(_intervals(frames, original, transitions[uid])) for uid, original in originals.items()}
    eligible = {uid: [False] * len(times) for uid in roster}
    routes = {}
    for uid, original in originals.items():
        states = [_base(p) for p in original]
        for start, stop in scopes[uid]:
            _recover_segment(times, original, states, matches[uid], start, stop, surface=surface, portal_points=portal_points[uid])
            eligible[uid][start:stop] = [True]*(stop-start)
        for i, allowed in enumerate(eligible[uid]):
            if not allowed and states[i].get('position') is not None:
                states[i].update(position=None, position_source=None, conditional_alive=False,
                                 identity_status='unassigned', observation_ids=[], uncertainty=None,
                                 method='invalid_view_or_inactive_life')
        routes[uid] = states
    residuals = propose(bundle, centers, routes, eligible) if centers else {}
    for uid, states in routes.items():
        original = originals[uid]
        for start, stop in scopes[uid]:
            if residuals.get(uid) or motion[uid] or native_by_player.get(uid):
                states[start:stop] = [_base(p) for p in original[start:stop]]
                _recover_segment(times, original, states, matches[uid], start, stop,
                                 residuals.get(uid), surface, motion[uid], portal_points[uid],
                                 native_centers=native_by_player.get(uid))
            boundaries = [start, *(i for i in range(start + 1, stop) if states[i].get('break_before')), stop]
            for left, right in zip(boundaries, boundaries[1:]):
                reconcile(times, states, original, left, right, SPEED, _fill)
            states[start]['break_before'] = True
        for i, e in transitions[uid].items():
            states[i].update(break_before=True, verified_displacement=e)
        for i, p in enumerate(states):
            if valid(frames[i]) and i and p.get('position') is not None and states[i-1].get('position') is not None:
                step = math.dist(p['position'], states[i-1]['position'])
                if step > 1. + SPEED*(times[i]-times[i-1]):
                    p['break_before'] = True
            elif not valid(frames[i]) or i == 0 or states[i-1].get('position') is None:
                p['break_before'] = True
    refine(times, bundle['roster'], routes, scopes, SPEED, surface)
    if centers:
        follow_terminal_groups(routes, scopes, times, centers, bundle['roster'], surface, SPEED)
    output_frames = []
    for i, f in enumerate(frames):
        row = {k: f[k] for k in ('round_uid','frame_id','video_ms','action_ms','view_valid') if k in f}
        row['validity'] = {k: v for k, v in f.get('validity', {}).items()
                           if k in ('layout_valid', 'registration_valid', 'cut')}
        row['players'] = []
        for p in f['players']:
            state = routes[p['player_uid']][i]
            reviewed_input = originals[p['player_uid']][i]
            if (reviewed_input.get('provenance', {}).get('human_confirmed') is True
                    and state.get('position') is not None and state['position'] == reviewed_input.get('position')
                    and state['method'] in ('input_reconstruction', 'shared_input_detection')):
                state['provenance'] = dict(reviewed_input['provenance'])
            row['players'].append(state)
        output_frames.append(row)
    return dict(schema_version='video-player-routes-1', coordinate_space='plot_percent',
                mode=bundle['mode'], asset_id=bundle['asset_id'], map_uid=bundle['map_uid'],
                roster=bundle['roster'], frames=output_frames, uncertainty_calibrated=False)
