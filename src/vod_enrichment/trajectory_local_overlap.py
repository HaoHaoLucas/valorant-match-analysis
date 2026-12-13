"""Opt-in two-player ownership alternatives between unambiguous portrait anchors."""
from collections import Counter
from itertools import combinations
from math import ceil, dist, log

from .trajectory_alternative_guards import WindowEvidence, protected_player
from .trajectory_route_appearance import named_root, valid

_RADIUS = 5.0
_WINDOW_MS = 1200
_MIN_MARGIN = 1.0


def _eligible(pair, team):
    a, b = pair
    x, y = a['player_uid'], b['player_uid']
    return (team.get(x) is not None and team.get(x) == team.get(y)
            and all(p.get('method') == 'v2_track_assignment' and p.get('position') is not None
                    and p['life_state'] == 'alive' and p['identity_status'] == 'ambiguous'
                    and {x, y} <= set(p.get('identity_candidates', ())) for p in pair)
            and dist(a['position'], b['position']) <= _RADIUS)


def _anchor(pair):
    return all(named_root(p) and p.get('method') == 'v2_track_assignment'
               and len(p['observation_ids']) == 1 for p in pair)


def _window(seed, times, frames, rows, uids):
    # Stop at the first reliable pair or any frame that cannot be reassigned.
    def boundary(direction):
        j = seed
        while 0 <= j < len(times) and abs(times[j] - times[seed]) <= _WINDOW_MS:
            if (not valid(frames[j]) or frames[j].get('round_uid') != frames[seed].get('round_uid')
                    or any(u not in rows[j] for u in uids)):
                return None
            pair = [rows[j][u] for u in uids]
            if any(
                p['life_state'] != 'alive' or p.get('position') is None or p.get('identity_conflict')
                or protected_player(p) or p.get('boundary_reason') or p.get('break_before')
                or p.get('life_segment_id') != rows[seed][p['player_uid']].get('life_segment_id')
                for p in pair
            ):
                return None
            if _anchor(pair):
                return j
            if any(p['identity_status'] != 'ambiguous' or p.get('method') not in
                   ('v2_track_assignment', 'v2_bracket') for p in pair):
                return None
            j += direction
        return None

    return boundary(-1), boundary(1)


def _choices(pair, evidence, uids, time):
    """An observation may change owner only if both owners survived candidate admission."""
    if _anchor(pair):
        return {0: 0.}
    ids = [p['observation_ids'][0] for p in pair]
    if ids[0] == ids[1]:
        return {0: 0.}
    if any(p['position_source'] != 'tracked' or not set(uids) <= set(p['identity_candidates'])
           for p in pair):
        return {0: 0.}
    costs = {0: 0., 1: .25}
    for j, did in enumerate(ids):
        if not evidence.allows(time, did, uids[1-j], allow_missing=True):
            return {0: 0.}
        det = evidence.detection(time, did) or {}
        vote = det.get('visual_identity_scores', det.get('identity_scores', {}))
        owner, other = vote.get(uids[j], 0.), vote.get(uids[1-j], 0.)
        if owner >= .8 or owner > 4 * max(other, .01):
            return {0: 0.}
        costs[1] += .25 * log((.05 + owner) / (.05 + other))
    return costs


def _paths(samples, times, pairs, evidence, uids):
    """Keep two lowest-cost complete paths per endpoint to detect near ties."""
    from .trajectory_v2 import SPEED

    first, last = samples[0], samples[-1]
    paths = {0: [(0., (0,))]}
    for i, j in zip(samples, samples[1:]):
        following = {}
        alpha = (times[j] - times[first]) / (times[last] - times[first])
        for flip, penalty in _choices(pairs[j], evidence, uids, times[j]).items():
            options = []
            for prev, candidates in paths.items():
                cost = penalty
                for slot in range(2):
                    pos = pairs[j][slot ^ flip]['position']
                    step = dist(pairs[i][slot ^ prev]['position'], pos)
                    if step > 2 + SPEED * (times[j] - times[i]):
                        break
                    expected = [(1-alpha)*x + alpha*y for x, y in
                                zip(pairs[first][slot]['position'], pairs[last][slot]['position'])]
                    cost += step ** 2 / (1 + SPEED * (times[j] - times[i])) ** 2 + .25 * dist(expected, pos) ** 2
                else:
                    options.extend((total + cost, path + (flip,)) for total, path in candidates)
            if options:
                following[flip] = sorted(options)[:2]
        paths = following
    return paths.get(0, [])


def _propose(samples, path, times, pairs, uids, surface):
    from .trajectory_v2 import SPEED, dense_state

    # Never move life/HUD metadata to a different UID or upgrade an ambiguous identity.
    replacements = []
    for slot, uid in enumerate(uids):
        measured = {}
        for i, flip in zip(samples, path):
            old, other = pairs[i][slot], pairs[i][slot ^ flip]
            if not flip:
                measured[i] = old
                continue
            new = dict(old, position=other['position'], observation_ids=other['observation_ids'],
                       identity_candidates=other['identity_candidates'], method='local_overlap_alternative',
                       identity_support_ids=[*pairs[samples[0]][slot]['observation_ids'],
                                             *pairs[samples[-1]][slot]['observation_ids']])
            measured[i] = new
            replacements.append((i, uid, new))
        cache = {}
        for k, (i, j) in enumerate(zip(samples, samples[1:])):
            if not (path[k] or path[k+1]):
                continue
            if surface is not None and j == i + 1:
                left, right = measured[i]['position'], measured[j]['position']
                n = max(1, ceil(2 * dist(left, right)))
                if any(surface.distance_at([(x*(n-k) + y*k) / n for x, y in zip(left, right)]) > .75
                       for k in range(n + 1)):
                    return []
            for t in range(i+1, j):
                old = pairs[t][slot]
                if old.get('support_ids') != pairs[i][slot]['observation_ids'] + pairs[j][slot]['observation_ids']:
                    return []
                bridge = dense_state(t, times, cache, samples, measured, 0, surface)
                if bridge['position_source'] != 'interpolated':
                    return []
                replacements.append((t, uid, {**old, **bridge, 'method': 'local_overlap_bridge'}))
    # Keep the native speed guard after re-interpolating changed spans.
    for slot, uid in enumerate(uids):
        changed = {i: p for i, u, p in replacements if u == uid}
        for i in range(samples[0]+1, samples[-1]+1):
            left = changed.get(i-1, pairs[i-1][slot])
            right = changed.get(i, pairs[i][slot])
            if dist(left['position'], right['position']) > 1 + SPEED * (times[i]-times[i-1]):
                return []
    return replacements


def resolve_local_overlaps(raw, routes, *, surface=None):
    """Return pair-atomic proposals and diagnostics, without changing the supplied data."""
    frames = routes['frames']
    times = [f['video_ms'] for f in frames]
    rows = [{p['player_uid']: p for p in f['players']} for f in frames]
    team = {p['player_uid']: p.get('team_uid') for p in routes['roster']}
    evidence = WindowEvidence(raw, team)
    blocked = set()
    seen = set()
    windows, proposals = [], []
    abstentions = Counter()
    for seed, row in enumerate(rows):
        uncertain = [p for p in row.values() if p['identity_status'] == 'ambiguous'
                     and p.get('method') == 'v2_track_assignment']
        for pair in combinations(uncertain, 2):
            if not _eligible(pair, team):
                continue
            uids = tuple(sorted(p['player_uid'] for p in pair))
            a, b = _window(seed, times, frames, rows, uids)
            if a is None or b is None:
                abstentions['unbracketed_seeds'] += 1
                continue
            key = (uids, a, b)
            if key in seen:
                continue
            seen.add(key)
            wid = f'{len(windows)}'
            audit = dict(window_id=wid, uids=list(uids), start_ms=times[a], end_ms=times[b])
            windows.append(audit)
            pairs = {i: [rows[i][u] for u in uids] for i in range(a, b+1)}
            samples = [i for i, ps in pairs.items() if all(p['method'] == 'v2_track_assignment' for p in ps)]
            reason = None
            if times[b]-times[a] > _WINDOW_MS or any(
                    not 0 < times[j]-times[i] <= 350 for i, j in zip(samples, samples[1:])):
                reason = 'time_gap'
            elif any((i, uid) in blocked for i in pairs for uid in uids):
                reason = 'conflicting_window'
            elif any((p['method'] == 'v2_track_assignment' and
                      (i not in samples or len(p.get('observation_ids', [])) != 1))
                     for i, ps in pairs.items() for p in ps):
                reason = 'unaligned_samples'
            elif evidence.blocked(times[a], times[b]) or any(
                    not evidence.allows(times[i], p['observation_ids'][0], p['player_uid'], allow_missing=True)
                    for i in samples for p in pairs[i]):
                reason = 'invalid_evidence'
            elif any(q.get('position') is not None and q['life_state'] != 'dead'
                     and min(dist(q['position'], p['position']) for p in ps) <= _RADIUS
                     for i, ps in pairs.items() for u, q in rows[i].items() if u not in uids):
                reason = 'crowd'
            else:
                paths = _paths(samples, times, pairs, evidence, uids)
                audit['hypotheses'] = [dict(cost=c, flips=list(path)) for c, path in paths]
                audit['sample_ms'] = [times[i] for i in samples]
                if not paths:
                    reason = 'unreachable'
                elif not any(paths[0][1]):
                    reason = 'baseline_preferred'
                elif len(paths) > 1 and paths[1][0] - paths[0][0] < _MIN_MARGIN:
                    reason = 'close_margin'
                elif surface is None and routes.get('solver', {}).get('map_surface'):
                    reason = 'missing_surface'
                else:
                    changes = _propose(samples, paths[0][1], times, pairs, uids, surface)
                    if not changes:
                        reason = 'incompatible_bridge'
                    elif any(q.get('position') is not None and q['life_state'] != 'dead'
                             and dist(q['position'], p['position']) <= _RADIUS
                             for i, _, p in changes for u, q in rows[i].items() if u not in uids):
                        reason = 'bridge_crowd'
                    else:
                        blocked.update((i, u) for i in pairs for u in uids)
                        proposals.extend(dict(window_id=wid, video_ms=times[i], player_uid=u, replacement=p)
                                         for i, u, p in changes)
            audit['decision'] = reason or 'accepted'
            if reason:
                abstentions[reason] += 1
    return dict(windows_evaluated=len(windows), windows_accepted=sum(w['decision'] == 'accepted' for w in windows),
                abstentions=dict(abstentions), windows=windows, proposals=proposals)
