"""Recover compact groups of unclaimed same-team detector centers at exact PTS."""
from __future__ import annotations

from collections import Counter, defaultdict
import math

from . import trajectory_route_appearance as appearance
from .trajectory_stage1_video import _colour_evidence


def _color(roi, cx, cy, radius):
    patch = appearance._patch(roi, cx, cy, radius)
    return _colour_evidence(patch, ring=True)['label'] if patch is not None else None


def _team_colors(votes, roster):
    # Infer each team's palette from separated named roots in this round.
    # A player contributes at most one vote; repeated frames do not outvote a teammate.
    per_team = defaultdict(Counter)
    for p in roster:
        counts = votes[p['player_uid']]
        if counts:
            color, n = counts.most_common(1)[0]
            if n >= 2 and n >= .8 * sum(counts.values()):
                per_team[p.get('team_uid')][color] += 1
    mapping = {}
    for team, counts in per_team.items():
        if team and len(counts) == 1:
            color, n = counts.most_common(1)[0]
            if n >= 2:
                mapping[color] = team
    return mapping if set(mapping) == {'red', 'teal'} and len(set(mapping.values())) == 2 else {}


def read_centers(bundle, source, observations):
    by_time = {f['video_ms']: f for f in bundle['frames'] if appearance.valid(f)}
    rid = bundle['frames'][0]['round_uid']
    samples = {}
    for o in observations:
        if (o.get('round_uid') == rid and o.get('view_valid') is True
                and o.get('video_ms') in by_time and o.get('detections')):
            samples.setdefault(o['video_ms'], []).extend(o['detections'])
    if not samples:
        return dict(team_colors={}, frames=[])
    reg = source['registration']
    diameter = source['avatar_diameter_px']
    radius = round(diameter/2)
    seeds = appearance.seed_centers(bundle['frames'], reg, diameter)
    votes = defaultdict(Counter)
    readings = []
    for t, roi in appearance._crops_at(source['media_path'], reg['rect'], set(samples) | set(seeds)):
        for uid, cx, cy, _ in seeds.get(t, []):
            hue = _color(roi, cx, cy, radius)
            if hue:
                votes[uid][hue] += 1
        if t not in samples:
            continue
        detections = []
        seen = set()
        for d in sorted(samples[t], key=lambda q: -q.get('detector_score', 0.)):
            ctr = d.get('center_px')
            pos = d.get('center_plot')
            if not ctr or not pos or d.get('detector_score', 0.) < .60 or d['detection_id'] in seen:
                continue
            if not all(math.isfinite(x) and 0 <= x <= 100 for x in pos):
                continue
            # Sparse and dense passes can expose the same physical circle.
            if any(math.dist(ctr, q['center_px']) < diameter*.30 for q in detections):
                continue
            seen.add(d['detection_id'])
            hue = _color(roi, round(ctr[0]), round(ctr[1]), radius)
            detections.append(dict(id=d['detection_id'], position=pos, center_px=ctr, color=hue))
        readings.append(dict(video_ms=t, detections=detections))
    return dict(team_colors=_team_colors(votes, bundle['roster']), frames=readings, avatar_diameter_px=diameter)


def _owner_position(p):
    # Only short, bracketed, resolved visual estimates may stand in for the
    # assigned center of another teammate. Broad priors provide no occupancy.
    if p.get('identity_status') != 'assigned' or p.get('position') is None:
        return None
    if p['position_source'] in ('observed', 'tracked'):
        return p['position']
    if p['position_source'] == 'interpolated':
        radius = (p.get('uncertainty') or {}).get('radius_percent')
        if radius is not None and radius <= 3.:
            return p['position']
    return None


def _overlapping_teammates(owners, detections, diameter):
    """Find one compact clump of touching icons, retaining the visible owners."""
    groups = {}
    for j in owners:
        neighbors = frozenset(k for k in owners if math.dist(
            detections[j]['center_px'], detections[k]['center_px']) <= diameter)
        if len(neighbors) >= 2 and all(math.dist(detections[a]['center_px'], detections[b]['center_px'])
                                       <= 1.4*diameter for a in neighbors for b in neighbors):
            groups[neighbors] = len(neighbors)
    top = [g for g, n in groups.items() if n == max(groups.values())]
    return sorted(top[0]) if len(top) == 1 else []


def _hidden_clump(weak, owned, all_visible, detections, color, diameter):
    """A weak hidden-member prior survives duplicate detector ownership in a pile."""
    if len(weak) != 1 or len(owned) < 3:
        return None
    # Convert native diameter using the separation between measured centers in
    # both spaces. Rotations do not affect a distance-based crowd test.
    pairs = [(math.dist(a['position'], b['position']), math.dist(a['center_px'], b['center_px']))
             for j,a in enumerate(detections) for b in detections[:j]
             if math.dist(a['center_px'], b['center_px']) >= 2*diameter]
    if not pairs:
        return None
    ratios = sorted(x/y for x,y in pairs)
    reach = diameter*ratios[len(ratios)//2]
    groups = {frozenset(v for v,q in owned.items() if math.dist(p,q) <= 1.45*reach)
              for p in owned.values()}
    groups = [g for g in groups if len(g) >= 2 and all(math.dist(owned[u],owned[v]) <= 1.9*reach
                                                        for u in g for v in g)]
    if not groups:
        return None
    largest = [g for g in groups if len(g)==max(map(len,groups))]
    if len(largest) != 1:
        return None
    group = sorted(largest[0])
    xy = [sum(owned[u][k] for u in group)/len(group) for k in (0,1)]
    seen = [d for d in detections if d['color'] == color and math.dist(d['position'], xy) < 1.4*reach]
    if not seen:
        return None
    # An unclaimed distant circle of the same team is a distinct hypothesis.
    for d in detections:
        if d['color'] == color and all(math.dist(d['position'],p) > .7*reach for p in owned.values()):
            return None
        if d['color'] is None and all(math.dist(d['position'],p) > reach for p in all_visible):
            return None
    return dict(position=xy, ids=[d['id'] for d in seen], candidates=sorted([*weak, *group]),
                accounted=len(owned), radius=100., membership_prior=True)


def _assign_centers(owned, detections, color):
    choices = []
    for uid, pos in owned.items():
        near = sorted((math.dist(pos, d['position']), j) for j, d in enumerate(detections)
                      if d['color'] in (None, color) and math.dist(pos, d['position']) <= 1.6)
        if not near:
            return None
        choices.append((uid, near))
    nearest = {near[0][1]: uid for uid, near in choices}
    if len(nearest) == len(owned):
        return nearest
    # At most four accounted teammates. A collision may have a second feasible
    # matching. Keep a fallback only when each named owner is unambiguous.
    def match(i, used):
        if i == len(choices):
            yield used
            return
        uid, near = choices[i]
        for _, j in near:
            if j not in used:
                yield from match(i + 1, {**used, j: uid})

    matches = match(0, {})
    first = next(matches, None)
    if first is not None and next(matches, None) is None:
        return first
    return None


def follow_terminal_groups(routes, scopes, times, evidence, roster, surface, speed):
    """Continue a previously located group up to death using only current teammate detections."""
    if not evidence.get('avatar_diameter_px') or not evidence.get('team_colors') or not evidence.get('frames'):
        return
    index = {t: i for i, t in enumerate(times)}
    samples = [(index[f['video_ms']], f['detections']) for f in evidence['frames']]
    diameter = evidence['avatar_diameter_px']
    colors = {team: color for color, team in evidence['team_colors'].items()}
    teams = {p['player_uid']: p.get('team_uid') for p in roster}
    for uid, intervals in scopes.items():
        color = colors.get(teams[uid])
        if color is None:
            continue
        states = routes[uid]
        for start, stop in intervals:
            if stop == len(times) or states[stop].get('life_source') != 'named_opponent_killfeed':
                continue
            first = stop - 1
            while (first > start and states[first].get('method') == 'inferred_prior_path'
                   and len(states[first].get('support', [])) == 1 and not states[first].get('break_before')):
                first -= 1
            seed = states[first]
            if seed.get('method') != 'possible_hidden_teammate' or stop - first < 3:
                continue
            peers = set(seed.get('identity_candidates') or []) - {uid}
            if len(peers) < 2:
                continue
            knots = [(first, seed['position'], seed['support'])]
            last_contact = first
            for i, ds in samples:
                if not first < i < stop:
                    continue
                previous, xy, _ = knots[-1]
                dt = times[i] - times[previous]
                if times[i] - times[last_contact] > 850 or dt > 2 * 850:
                    break
                hits = {}
                compatible = [d for d in ds if d['color'] in (None, color)]
                for peer in sorted(peers):
                    pos = _owner_position(routes[peer][i])
                    if pos is None:
                        continue
                    near = min(compatible, key=lambda d: math.dist(pos, d['position']), default=None)
                    if near and math.dist(pos, near['position']) <= 1.6:
                        hits[near['id']] = (peer, near)
                group = [d for _, d in hits.values()]
                if len(group) < 2:
                    # One identified peer in a touching pair can keep contact between
                    # two confirmed group samples. It cannot supply a position on its own.
                    if group and any(
                        d['id'] != group[0]['id'] and color in (d['color'], group[0]['color'])
                        and math.dist(d['center_px'], group[0]['center_px']) <= diameter
                        and math.dist(xy, d['position']) <= speed * dt for d in compatible
                    ):
                        last_contact = i
                    continue
                if any(math.dist(a['center_px'], b['center_px']) > 1.5 * diameter
                       for j, a in enumerate(group) for b in group[:j]):
                    break
                point = [sum(d['position'][axis] for d in group) / len(group) for axis in (0, 1)]
                if math.dist(xy, point) > speed * dt or (surface and not surface.straight_clear(xy, point)):
                    continue
                last_contact = i
                knots.append((i, point, [dict(video_ms=times[i], detections=sorted(hits),
                                              teammate_uids=sorted(peer for peer, _ in hits.values()))]))
            if len(knots) < 3:
                continue
            for n, (i, xy, support) in enumerate(knots):
                j, end, extra = knots[n + 1] if n + 1 < len(knots) else (stop, xy, [])
                for k in range(max(first + 1, i), j):
                    phase = (times[k] - times[i]) / (times[j] - times[i])
                    state = states[k]
                    state.update(position=[x + phase * (y - x) for x, y in zip(xy, end)],
                                 method='terminal_team_region', position_source='prior_only', identity_status='ambiguous',
                                 support=support + extra, identity_candidates=sorted({uid, *peers}),
                                 uncertainty=dict(basis='terminal_team_region', radius_percent=100., full_map=True))


def propose(bundle, evidence, first_pass, eligible):
    """A compact residual gives a region; a roster subtraction never proves identity."""
    times = {f['video_ms']: i for i, f in enumerate(bundle['frames'])}
    teams = defaultdict(list)
    for p in bundle['roster']:
        teams[p.get('team_uid')].append(p['player_uid'])
    by_player = {p['player_uid']: {} for p in bundle['roster']}
    for sample in evidence['frames']:
        i = times[sample['video_ms']]
        ds = sample['detections']
        for color, team in evidence['team_colors'].items():
            alive = [u for u in teams[team] if eligible[u][i]]
            named = {u: _owner_position(first_pass[u][i]) for u in alive}
            owned = {u: pos for u, pos in named.items() if pos is not None}
            weak = [u for u, pos in named.items() if pos is None]
            if not weak or len(weak) > 2 or not owned:
                continue
            # A partially visible group can still locate a region when a nearby
            # teammate's identity is ambiguous. This pass never assigns a UID.
            for uid in weak:
                target = first_pass[uid][i]
                if target.get('position_source') not in (None, 'prior_only', 'group_shared', 'extrapolated'):
                    continue
                nearby = dict(owned)
                for other in weak:
                    state = first_pass[other][i]
                    if (other != uid and state.get('position_source') in ('interpolated', 'tracked', 'extrapolated')
                            and state.get('position') is not None and any(
                                d['color'] in (color, None) and math.dist(d['position'],state['position']) <= 1.5 for d in ds)):
                        nearby[other] = state['position']
                if len(nearby) < len(alive)-1:
                    continue
                visible = [pos for route in first_pass.values() if (pos := _owner_position(route[i])) is not None]
                crowd = _hidden_clump([uid], nearby, visible, ds, color, evidence['avatar_diameter_px'])
                if crowd and (len(weak) == 1 or target.get('position') is None
                              or math.dist(crowd['position'], target['position']) <= 12):
                    by_player[uid][i] = crowd
            # Solo subtraction below still requires distinct detector resources.
            used = _assign_centers(owned, ds, color)
            if used is not None:
                remaining = [d for j, d in enumerate(ds) if j not in used and d['color'] == color]
                uncolored = [d for j, d in enumerate(ds) if j not in used and d['color'] is None]
                if not remaining and len(weak) == 1:
                    cluster = _overlapping_teammates(used, ds, evidence['avatar_diameter_px'])
                    if not cluster:
                        continue
                    # Seeing teammates overlap does not locate an entirely hidden
                    # player. Offer this alternative only to a stale or null prior.
                    state = first_pass[weak[0]][i]
                    if state.get('position_source') not in (None, 'prior_only'):
                        continue
                    supporting = [ds[j] for j in cluster]
                    xy = [sum(d['position'][k] for d in supporting)/len(supporting) for k in (0, 1)]
                    if any(math.dist(xy, d['position']) > 4 for d in uncolored):
                        continue
                    by_player[weak[0]][i] = dict(position=xy, ids=[d['id'] for d in supporting],
                        candidates=[*weak, *[used[j] for j in cluster]], accounted=len(owned),
                        radius=100., membership_prior=True)
                    continue
                if not remaining or len(remaining) > len(weak)+1:
                    continue
                xy = [sum(d['position'][k] for d in remaining)/len(remaining) for k in (0, 1)]
                spread = max(math.dist(xy, d['position']) for d in remaining)
                if spread > 2.5 or any(math.dist(xy, d['position']) > 3. for d in uncolored):
                    continue
                # Do not assign two identities to one center by elimination.
                # Multi-player regions require enough actual compact candidates.
                if len(remaining) < len(weak):
                    continue
                record = dict(position=xy, ids=[d['id'] for d in remaining],
                              candidates=weak, accounted=len(owned), radius=2.+spread)
                for uid in weak:
                    by_player[uid][i] = record
    for m in [*evidence.get('portrait_sequences', []), *evidence.get('residual_portraits', [])]:
        uid, i = m['player_uid'], times[m['video_ms']]
        if eligible[uid][i]:
            by_player[uid][i] = dict(position=m['position'], ids=[m['detection_id']], candidates=[uid],
                                     radius=2., residual_portrait=m)
    return by_player
