"""Use nearby named teammates to refine an ambiguous, already estimated position."""
import bisect
import math

from .trajectory_route_continuity import consistent_knots


def _stable(state):
    return (state.get('position') is not None and state.get('identity_status') == 'assigned'
            and state.get('position_source') in ('observed', 'tracked', 'interpolated'))


def _candidate(i, uid, teams, routes, times, anchors, barriers, speed):
    base = routes[uid][i]['position']
    loc = bisect.bisect_left(anchors, i)
    hypotheses = []
    for a in anchors[max(0, loc-1):loc+1]:
        age = abs(times[i]-times[a])
        if not 0 < age <= 4000:
            continue
        own = routes[uid][a]['position']
        for peer in teams[uid]:
            states = routes[peer]
            epochs, coverage = barriers[peer]
            if not (_stable(states[a]) and _stable(states[i])) or epochs[a] != epochs[i]:
                continue
            first, last = sorted((a,i))
            # At least half the interval must retain an individually identified neighbor.
            if 2*(coverage[last+1]-coverage[first]) < last-first+1:
                continue
            old, now = states[a]['position'], states[i]['position']
            gap = math.dist(own, old)
            if gap > 4.25 or math.dist(base, now) > 6:
                continue
            decay = math.exp(-age/2000)
            point = [v + (x-y)*decay for v,x,y in zip(now, own, old)]
            if (not all(0 <= x <= 100 for x in point) or math.dist(point,base) > 5
                    or math.dist(point,own) > speed*age+.5):
                continue
            hypotheses.append((point, decay*math.exp(-gap/2.2), peer, times[a]))
    if not hypotheses:
        return None
    weight = sum(w for _,w,_,_ in hypotheses)
    point = [(base[k]+sum(p[k]*w for p,w,_,_ in hypotheses)/weight)/2 for k in (0,1)]
    evidence = sorted({(peer, t) for _,_,peer,t in hypotheses})
    return point, evidence


def _apply(times, states, proposals, left, right, speed, surface):
    # Keep both neighboring positions exact. A compatible subsequence of the
    # proposals can be connected by linear interpolation without a speed jump.
    idx = [left]
    points = [states[left]['position']]
    for i in range(left+1, right):
        if i not in proposals:
            continue
        point = proposals[i][0]
        if (math.dist(points[0], point) <= speed*(times[i]-times[left])+1e-8
                and math.dist(point, states[right]['position']) <= speed*(times[right]-times[i])+1e-8):
            idx.append(i)
            points.append(point)
    if len(idx) == 1:
        return []
    idx.append(right)
    points.append(states[right]['position'])
    nodes = consistent_knots([times[i] for i in idx], points, [1.]*len(idx), speed)
    if nodes[0] != 0 or nodes[-1] != len(idx)-1:
        return []
    updates = []
    for a,b in zip(nodes, nodes[1:]):
        lo, hi = idx[a], idx[b]
        for i in range(lo+1, hi+1):
            if i == right:
                continue
            t = (times[i]-times[lo])/(times[hi]-times[lo])
            xy = [(1-t)*x+t*y for x,y in zip(points[a],points[b])]
            if surface and surface.distance_at(xy) > max(.75,surface.distance_at(states[i]['position'])):
                # Preserve the original midpoint as a fixed knot and solve each side
                # separately when a long proposal would clip an artwork boundary.
                mid = (left+right)//2
                result = []
                for start,stop in ((left,mid),(mid,right)):
                    if stop-start > 1:
                        result.extend(_apply(times,states,proposals,start,stop,speed,surface))
                return result
            evidence = sorted({e for k in (lo,hi) if k in proposals for e in proposals[k][1]})
            updates.append((i, xy, evidence))
    return updates


def _windows(times, states, proposals, start, stop):
    # Named observations arrive less often than presentation frames. Connect
    # short gaps between neighbor readings only while the subject remains a prior.
    def eligible(i):
        return (start <= i < stop and states[i].get('position_source') in ('prior_only','extrapolated')
                and states[i].get('identity_status') == 'ambiguous')
    indices = list(proposals)
    j = 0
    previous_end = start
    while j < len(indices):
        k = j+1
        while (k < len(indices) and times[indices[k]]-times[indices[k-1]] <= 300
               and all(eligible(i) for i in range(indices[k-1]+1, indices[k]))):
            k += 1
        first, last = indices[j], indices[k-1]
        left, right = first, last
        # Leave space to blend back to the unchanged trajectory on both sides.
        while left > previous_end and eligible(left) and times[first]-times[left] < 140:
            left -= 1
        while right < stop-1 and eligible(right) and times[right]-times[last] < 140:
            right += 1
        previous_end = right
        j = k
        if (right > left+1 and states[left].get('position') is not None
                and states[right].get('position') is not None):
            yield left, right


def refine(times, roster, routes, scopes, speed, surface):
    teams = {p['player_uid']: [q['player_uid'] for q in roster if q['team_uid'] == p['team_uid'] and q != p]
             for p in roster}
    barriers = {}
    for uid, states in routes.items():
        epoch = 0
        series = []
        for p in states:
            if p.get('break_before') or p.get('position') is None:
                epoch += 1
            series.append(epoch)
        coverage = [0]
        for p in states:
            coverage.append(coverage[-1] + int(_stable(p)))
        barriers[uid] = (series, coverage)
    # Only assigned teammates lend motion. Refined ambiguous estimates can never
    # influence another player or recursively acquire an observation ID.
    for uid, spans in scopes.items():
        states = routes[uid]
        for start,stop in spans:
            anchors = [i for i in range(start,stop) if _stable(states[i])
                       and states[i]['position_source'] in ('observed','tracked')]
            proposals = {}
            for i in range(start+1,stop-1):
                p = states[i]
                if (p.get('position_source') not in ('prior_only','extrapolated')
                        or p.get('identity_status') != 'ambiguous' or (p.get('navigation') and surface is None)):
                    continue
                match = _candidate(i, uid, teams, routes, times, anchors, barriers, speed)
                if match:
                    proposals[i] = match
            for left,right in _windows(times, states, proposals, start, stop):
                updates = _apply(times, states, proposals, left, right, speed, surface)
                for i,xy,evidence in updates:
                    p = states[i]
                    shift = math.dist(p['position'],xy)
                    if shift < 1e-9:
                        continue
                    p['overlap_prior'] = dict(previous_position=p['position'], previous_method=p['method'],
                        named_neighbors=[dict(player_uid=peer, anchor_ms=t) for peer,t in evidence])
                    if p.get('navigation'):
                        p['navigation'] = 'overlap_prior_checked_on_registered_map'
                    p.update(position=xy, method='nearby_teammate_motion_prior')
                    uncertainty = dict(p.get('uncertainty') or {})
                    radius = min(100., (uncertainty.get('radius_percent') or 0)+shift)
                    p['uncertainty'] = dict(uncertainty, radius_percent=radius, full_map=radius >= 100,
                                            basis=p['method'], confidence=None)
