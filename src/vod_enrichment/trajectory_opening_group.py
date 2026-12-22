"""Trace a missing icon through a moving group without borrowing its identity."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _estimate, _safe_edges
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _is_native, _root
from .trajectory_opening_paths import _sample

from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_v2 import SPEED


def _windows(frames):
    """Only unsupported opening holds or long uninterrupted V2 interpolations."""
    for slot, state in enumerate(frames[0]["players"]):
        start = 0
        method = state.get("method")
        for i, frame in enumerate(frames[1:], 1):
            current = frame["players"][slot].get("method")
            if current == method:
                continue
            duration = frame["video_ms"] - frames[start]["video_ms"]
            if 4000 <= duration <= 20000 and (
                (start == 0 and method == "v2_last_or_next_location")
                or (start > 0 and method == "v2_bracket")
            ):
                yield state["player_uid"], start, i
            method, start = current, i


def _anchor(s, uid, i, step):
    """Validate the measured end of a gap against three independent portraits."""
    edge = s.times[i]
    p = s.player(edge, uid)
    ids = p.get("observation_ids", ())
    if (
        not valid_point(p.get("position"))
        or len(ids) != 1
        or s.owners.get(ids[0]) != [uid]
        or ids[0] not in s.dets
        or s.dets[ids[0]][0] != edge
        or p.get("position_source") not in ("tracked", "observed")
    ):
        return
    det = s.dets[ids[0]][1]
    if (
        not _allowed(s, uid, ids[0])
        or not _is_native(det)
        or det.get("visual_team_uid") != s.teams[uid]
        or dist(p["position"], det["center_plot"]) > 0.01
    ):
        return
    roots = []
    for j in range(i, len(s.times) if step > 0 else -1, step):
        t = s.times[j]
        if abs(t - edge) > 1000:
            break
        if t in s.obs and _root(s, t, uid):
            if (
                dist(p["position"], s.player(t, uid)["position"])
                > abs(edge - t) * SPEED + 1e-6
            ):
                return
            roots.extend(s.player(t, uid)["observation_ids"])
            if len(roots) == 3:
                span = s.times[min(i, j) : max(i, j) + 1]
                if s.continuous(span, uid) and s.native_span(uid, span):
                    return edge, p["position"], [ids[0], *roots]


def _foreground(s, surface, uid, peer, span, ticks, opening, split=False):
    if not s.continuous(span, peer, opening=opening) or not s.native_span(peer, span):
        return
    rows = []
    shared = Counter()
    direct = 0
    for t in ticks:
        hit = _center(s, surface, uid, t, peer, (), opening)
        if hit:
            xy, oid = hit
            rows.append((t, xy, [oid], 1))
            shared.update(v for v in s.owners[oid] if v != peer)
            direct += _root(s, t, peer, peer=True)
    # A single far endpoint cannot choose among unrelated opening tracks.
    # Require repeated overlap with two distinct members of the moving group.
    if opening and sum(count >= 8 for count in shared.values()) < 2:
        return
    if split:
        if len(rows) < 0.6 * len(ticks) or direct < 0.55 * len(ticks):
            return
    elif len(rows) < 0.8 * len(ticks) or direct < (0.3 if opening else 0.75) * len(
        ticks
    ):
        return
    path = _knots(rows)
    if (
        len(path) < 10
        or path[0][0] - span[0] > (1300 if opening else 450)
        or span[-1] - path[-1][0] > 450
        or any(
            q[0] - p[0] > (2100 if split else 900 if opening else 450)
            for p, q in pairwise(path)
        )
    ):
        return
    return path


def _split_anchor(s, uid, start):
    """A shared box immediately after a clean measurement cannot own the chord."""
    t = s.times[start - 1]
    shared = s.player(t, uid)
    ids = shared.get("support_ids", ())
    if (
        shared.get("position_source") != "group_shared"
        or len(ids) != 1
        or ids[0] not in s.dets
        or t - s.times[0] > 15000
    ):
        return
    stamp = s.dets[ids[0]][0]
    if stamp not in s.index or not 0 < t - stamp <= 120 or not _root(s, stamp, uid):
        return
    span = s.times[s.index[stamp] : start]
    if not s.continuous(span, uid) or not s.native_span(uid, span):
        return
    return _anchor(s, uid, s.index[stamp], -1)


def _proposal(s, surface, uid, start, stop, *, split=False):
    opening = start == 0
    span = s.times[max(0, start - 1) : stop + 1]
    # The shared contact and the first chord frame are distinct tracker
    # segments. Validate both and retain the break on the chord itself.
    if not s.continuous(
        span[1:] if split else span, uid, opening=opening
    ) or not s.native_span(uid, span):
        return
    right = _anchor(s, uid, stop, 1)
    left = None if opening else _anchor(s, uid, start - 1, -1)
    if split:
        before, after = s.player(span[0], uid), s.player(span[1], uid)
        if (
            opening
            or left
            or span[1] - span[0] > 120
            or before.get("life_segment_id") != after.get("life_segment_id")
        ):
            return
        left = _split_anchor(s, uid, start)
    if not right or not (opening or left):
        return
    edges = [a for a in (left, right) if a]
    required = {edge[2][0] for edge in edges}
    times = s.times[start:stop]
    for t in times:
        p = s.player(t, uid)
        if (
            p.get("position_source") != ("prior_only" if opening else "interpolated")
            or not valid_point(p.get("position"))
            or p.get("observation_ids")
            or set(p.get("support_ids", ())) != required
            or (opening and dist(p["position"], right[1]) > 0.01)
            or p.get("rejected_prior_id")
            or (p.get("break_before") and not (split and t == times[0]))
            or p.get("boundary_reason")
            or p.get("identity_status") != "ambiguous"
        ):
            return
    ticks = s.ot[bisect_left(s.ot, span[0]) : bisect_right(s.ot, span[-1])]
    if len(ticks) < 25:
        return
    diameter = s.raw["avatar_diameter_px"] * 100 / s.src["registration"]["rect"][2]
    if split:
        # Reject ambiguity before considering which portrait has better coverage.
        near = [
            v
            for v, team in s.teams.items()
            if v != uid
            and team == s.teams[uid]
            and all(
                (xy := s.player(edge[0], v).get("position")) and dist(xy, edge[1]) <= 3
                for edge in edges
            )
        ]
        if len(near) != 1:
            return
    paths = []
    for peer, team in s.teams.items():
        if team != s.teams[uid] or peer == uid:
            continue
        if split and peer != near[0]:
            continue
        path = _foreground(s, surface, uid, peer, span, ticks, opening, split)
        if not path or dist(path[-1][1], right[1]) > diameter * (1.5 if opening else 1):
            continue
        if left and dist(path[0][1], left[1]) > diameter:
            continue
        paths.append((peer, path))
    if len(paths) != 1:
        return
    peer, path = paths[0]
    if dist(path[0][1], path[-1][1]) < 2 * diameter:
        return
    # The last overlapping center may already be a portrait width away.
    # Allow 1.5 s for separation instead of snapping to the measured edge.
    knots = [
        x
        for x in path
        if right[0] - x[0] >= 1500 and (not left or x[0] - left[0] >= 1500)
    ]
    if len(knots) < 5:
        return
    if left:
        knots.insert(0, left)
    knots.append(right)
    stamps = [k[0] for k in knots]
    changes = {}
    for i, t in enumerate(times, start):
        p = s.player(t, uid)
        xy, support = _sample(knots, stamps, max(stamps[0], t))
        if (
            not valid_point(xy)
            or surface.distance_at(xy) > 1.5
            or _conflict(s, uid, t, xy)
        ):
            return
        changes[i] = _estimate(
            p, xy, support, "moving_group_estimate", 8, related=[peer], hold=opening
        )
    if (
        max(
            dist(p["position"], s.player(s.times[i], uid)["position"])
            for i, p in changes.items()
        )
        < (diameter if split else 2 * diameter)
        or not _safe_edges(s, uid, changes)
        or carrier_conflict(
            s.raw,
            uid,
            [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
        )
    ):
        return
    return changes


def repair(raw, routes, source, *, surface):
    """Stage on the unchanged observer grid. No observation changes ownership."""
    receipt = dict(windows=[], applied_cells=0)
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return receipt
    pending = []
    for uid, start, stop in _windows(s.frames):
        changes = _proposal(s, surface, uid, start, stop)
        if changes:
            pending.append((uid, changes))
    for uid, changes in pending:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[uid]] = p
        receipt["windows"].append(
            dict(
                uid=uid,
                start=s.times[min(changes)],
                end=s.times[max(changes)],
                status="accepted",
                applied_cells=len(changes),
            )
        )
        receipt["applied_cells"] += len(changes)
    return receipt
