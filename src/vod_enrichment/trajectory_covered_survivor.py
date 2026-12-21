"""Link separate sightings of the same competing portrait through a measured overlap."""

from itertools import combinations, pairwise
from math import dist

from .trajectory_hole_paths import _center
from .trajectory_observer_index import _root
from .trajectory_surviving_portrait import _alternates, _follow


def _covered(s, surface, uid, left, right):
    """The rival must be seen on both sides of a single compact foreground."""
    start, origin, *_ = left[-1]
    end, dest, *_ = right[0]
    if not 2200 < end - start <= 6500 or dist(origin, dest) > 12:
        return
    if sum(x[3] for x in left) < 8 or sum(x[3] for x in right) < 3:
        return
    span = s.times[s.index[start] : s.index[end] + 1]
    if not s.continuous(span, uid):
        return
    ticks = [t for t in s.ot if start < t < end]
    if len(ticks) < 15 or sum(_root(s, t, uid) for t in ticks) < 0.8 * len(ticks):
        return
    peers = [
        v
        for v in s.teams
        if v != uid and s.teams[v] == s.teams[uid] and s.continuous(span, v)
    ]
    rows = []
    for t in ticks:
        ratio = (t - start) / (end - start)
        guess = [a + ratio * (b - a) for a, b in zip(origin, dest)]
        centers = {}
        for v in peers:
            hit = _center(s, surface, uid, t, v, (), False)
            if hit and dist(hit[0], guess) < 4:
                centers[hit[1]] = hit[0]
        if not centers:
            continue
        if any(dist(a, b) > 5 for a, b in combinations(centers.values(), 2)):
            continue
        xy = [
            sum(pos[axis] for pos in centers.values()) / len(centers) for axis in (0, 1)
        ]
        rows.append((t, xy, list(centers), int(_root(s, t, uid))))
    if (
        len(rows) < 0.85 * len(ticks)
        or max(b - a for a, b in pairwise([start, *[r[0] for r in rows], end])) > 450
    ):
        return
    return rows


def proposals(s, surface):
    for uid, member in s.roster.items():
        if member["agent"] != "yoru":
            continue
        for left, right in pairwise(_alternates(s, uid)):
            # Keep the fork origin when it still anchors a shared group.
            first = s.index[left[0][0]]
            if (
                first
                and s.player(s.times[first - 1], uid).get("method")
                == "v2_visible_team_group"
            ):
                left = left[1:]
            if not left:
                continue
            bridge = _covered(s, surface, uid, left, right)
            if not bridge:
                continue
            plan = _follow(s, uid, left + bridge + right)
            if not plan or plan["reason"] != "surviving_portrait":
                continue
            plan.update(
                reason="covered_survivor",
                covered_ticks=len(bridge),
                observed_pairs=sum(row[3] for row in left + right),
            )
            yield plan
