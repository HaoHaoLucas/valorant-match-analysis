"""Recover covered teammates using repeated contacts with one measured foreground."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby, pairwise
from math import dist

from .trajectory_branch_paths import _estimate, _safe_edges
from .trajectory_hidden_teammate import _conflict, _edges
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _root
from .trajectory_opening_paths import _sample
from .trajectory_pair_identity import ambiguous_pair
from .trajectory_overlap_chain import _candidate, _reachable, _consistent
from .trajectory_overlap_recovery import _missing
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict


def _outside(s, surface, u, others, edge, step):
    """Find an independently measured contact. Never chain estimates."""
    start = s.times[edge]
    seen = 0
    for i in range(edge + step, len(s.times) if step > 0 else -1, step):
        t = s.times[i]
        p = s.player(t, u)
        if (
            abs(t - start) > 2500
            or not s.continuous([t], u)
            or p.get("life_segment_id") != s.player(start, u).get("life_segment_id")
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or s.raw["frames"][i].get("cut")
            or abs(t - s.times[i - step]) > 120
        ):
            return
        if p.get("method") not in (
            "overlap_chain_estimate",
            "overlapping_center_estimate",
            "hidden_teammate_estimate",
            "v2_last_or_next_location",
            "v2_track_assignment",
            "v2_bracket",
            "v2_visible_team_group",
            None,
        ):
            return
        if t not in s.obs:
            continue
        seen += 1
        edge_hit = _edges(s, surface, u, others, i)
        if edge_hit:
            # A shared observation already has measured owners. For a pair,
            # only the secondary center must be free of other references.
            if len(edge_hit[2]) > 1 and not s.available_center(u, edge_hit[2][0]):
                return
            return edge_hit
        center = _center(s, surface, u, t, u, (), False)
        if center:
            options = []
            for v in others:
                peer = _center(s, surface, u, t, v, (), False)
                if (
                    peer
                    and peer[1] != center[1]
                    and _root(s, t, v, peer=True)
                    and dist(peer[0], center[0]) < 3.4
                ):
                    options.append((t, center[0], [center[1], peer[1]], v))
            if len(options) == 1:
                return options[0]
            if seen >= 3:
                return


def _agrees(s, u, i, xy, step):
    if not _reachable(s, u, i, xy, step):
        return False
    # A route restart suppresses the usual speed check. Also test the first
    # neighboring estimate, which need not be a direct portrait.
    for j in range(i + step, len(s.times) if step > 0 else -1, step):
        dt = abs(s.times[j] - s.times[i])
        if dt > 2000:
            break
        q = s.player(s.times[j], u)
        if q.get("position") and q.get("position_source") != "prior_only":
            return dist(xy, q["position"]) <= 3.5 + 0.006 * dt
    return True


def _offset(s, v, t, hints, ids):
    """Smooth local double-center offsets, fading to zero under full cover."""
    closest = min(hints, key=lambda hit: abs(hit[0] - t))
    dt = abs(closest[0] - t)
    ids.extend(closest[2])
    if dt >= 1200:
        return [0, 0]
    shift = [0.0, 0.0]
    total = 0.0
    # Blend nearby contacts instead of snapping to another offset on a
    # midpoint. Keep every contributing detection as an audit witness.
    for when, point, support, _ in hints:
        delta = abs(when - t)
        if delta >= min(dt + 300, 1200):
            continue
        base = s.player(when, v).get("position")
        if not base:
            return
        weight = 1 - (delta - dt) / 300
        total += weight
        ids.extend(support)
        for axis in (0, 1):
            shift[axis] += weight * (point[axis] - base[axis])
    return [0.6 * (1 - dt / 1200) * value / total for value in shift]


def _plan(s, surface, u, others, a, b):
    times = s.times[a : b + 1]
    if (
        not 350 <= times[-1] - times[0] <= 16000
        or len({s.player(t, u).get("life_segment_id") for t in times}) != 1
        or any(y - x > 120 for x, y in pairwise(times))
        or any(s.raw["frames"][i].get("cut") for i in range(a, b + 1))
    ):
        return
    ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
    contacts = defaultdict(list)
    for t in ticks:
        if any(
            s.player(t, v).get("life_state") != "dead"
            and not s.player(t, v).get("position")
            for v in others
        ):
            return
        hit = _candidate(s, surface, u, others, t)
        if hit and hit[4] and hit[5] >= 0.55 and s.available_center(u, hit[2][0]):
            contacts[hit[3]].append(hit[:4])
    flanks = [
        x
        for x in (
            _outside(s, surface, u, others, a, -1),
            _outside(s, surface, u, others, b, 1),
        )
        if x
    ]
    peers = {x[3] for x in flanks}
    for v, hits in contacts.items():
        if len(hits) >= 5 and hits[-1][0] - hits[0][0] >= 350:
            peers.add(v)
    if len(peers) != 1:
        return
    v = next(iter(peers))
    hints = sorted(flanks + contacts[v])
    # Even a brief rival contact far from the candidate path can indicate
    # that the free center is an unrelated teammate or a map marker.
    for w, entries in contacts.items():
        if w != v and any(
            (pt := s.player(t, v).get("position")) and dist(xy, pt) > 7
            for t, xy, *_ in entries
        ):
            return
    first = min(times[0], hints[0][0])
    last = max(times[-1], hints[-1][0])
    if not s.continuous(s.times[s.index[first] : s.index[last] + 1], v):
        return
    rows = []
    for t in ticks:
        c = _center(s, surface, u, t, v, (), False)
        if c:
            rows.append((t, c[0], [c[1]], 1))
    strong = sum(_root(s, t, v, peer=True) for t, *_ in rows)
    if (
        len(rows) < max(6, 0.60 * len(ticks))
        or strong < 0.40 * len(ticks)
        or not flanks
        and strong < 10
    ):
        return
    path = _knots(rows)
    stamps = [row[0] for row in path]
    if (
        len(path) < 0.85 * len(rows)
        or max(y - x for x, y in pairwise([times[0], *stamps, times[-1]])) > 520
    ):
        return
    changes = {}
    for i, t in enumerate(times, a):
        xy, ids = _sample(path, stamps, min(stamps[-1], max(t, stamps[0])))
        anchor = min(hints, key=lambda row: abs(row[0] - t))
        dt = abs(t - anchor[0])
        if dt > 3500 and (dt > 10000 or dist(xy, anchor[1]) > 3.5):
            continue
        shift = _offset(s, v, t, hints, ids)
        if shift is None:
            return
        xy = [x + delta for x, delta in zip(xy, shift, strict=True)]
        if _conflict(s, u, t, xy):
            return
        p = s.player(t, u)
        if p.get("rejected_prior_id") in ids or surface.distance_at(xy) > 1.5:
            return
        changes[i] = _estimate(
            p, xy, ids, "companion_gap_estimate", 7, related=[v], hold=True
        )
    if not changes or len(changes) != max(changes) - min(changes) + 1:
        return
    a, b = min(changes), max(changes)
    # V2 starts a new path after every missing cell. Retain both external
    # boundaries but restore links *inside* a single verified estimate. Do
    # this before _safe_edges so the speed limit is checked on every link.
    for i, replacement in changes.items():
        native = next(
            (q for q in s.raw["frames"][i]["players"] if q["player_uid"] == u), None
        )
        if (
            not native
            or native.get("life_state") == "dead"
            or native.get("verified_displacement")
            or native.get("verified_life_return")
            or native.get("boundary_reason")
            or native.get("provenance", {}).get("human_confirmed")
            or i > a
            and native.get("break_before")
        ):
            return
        replacement["break_before"] = i == a
    if (
        not _agrees(s, u, a, changes[a]["position"], -1)
        or not _agrees(s, u, b, changes[b]["position"], 1)
        or ambiguous_pair(s, u, changes, contacts[v])
        or not _safe_edges(s, u, changes)
        or carrier_conflict(
            s.raw,
            u,
            [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
        )
    ):
        return
    return dict(
        uid=u,
        kind="companion_gap_estimate",
        reason="measured_contact" if flanks else "repeated_contact",
        start=s.times[a],
        end=s.times[b],
        foreground=[v],
        strong=strong,
        native_pairs=len(hints),
    ), changes


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    receipt = dict(windows=[], applied_cells=0)
    if not s:
        return receipt
    pending = []
    for u in s.teams:
        others = sorted(v for v in s.teams if v != u and s.teams[v] == s.teams[u])
        missing = [
            i
            for i, t in enumerate(s.times)
            if not s.player(t, u).get("position") and _missing(s, t, u)
        ]
        plans = []
        for _, group in groupby(enumerate(missing), key=lambda item: item[1] - item[0]):
            indices = [i for _, i in group]
            plan = _plan(s, surface, u, others, indices[0], indices[-1])
            if plan:
                plans.append(plan)
        plans = _consistent(s, plans)
        if plans and _safe_edges(
            s, u, {i: p for _, changes in plans for i, p in changes.items()}
        ):
            pending.extend(plans)
    for report, changes in pending:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[report["uid"]]] = p
        receipt["windows"].append(
            dict(report, status="accepted", applied_cells=len(changes))
        )
        receipt["applied_cells"] += len(changes)
    return receipt
