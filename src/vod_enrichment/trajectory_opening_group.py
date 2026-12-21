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
from .trajectory_route_surface import load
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


def _foreground(s, surface, uid, peer, span, ticks, opening):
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
    if len(rows) < 0.8 * len(ticks) or direct < (0.3 if opening else 0.75) * len(ticks):
        return
    path = _knots(rows)
    if (
        len(path) < 10
        or path[0][0] - span[0] > (1300 if opening else 450)
        or span[-1] - path[-1][0] > 450
        or any(q[0] - p[0] > (900 if opening else 450) for p, q in pairwise(path))
    ):
        return
    return path


def _proposal(s, surface, uid, start, stop):
    opening = start == 0
    span = s.times[max(0, start - 1) : stop + 1]
    if not s.continuous(span, uid, opening=opening) or not s.native_span(uid, span):
        return
    right = _anchor(s, uid, stop, 1)
    left = None if opening else _anchor(s, uid, start - 1, -1)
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
            or p.get("break_before")
            or p.get("boundary_reason")
            or p.get("identity_status") != "ambiguous"
        ):
            return
    ticks = s.ot[bisect_left(s.ot, span[0]) : bisect_right(s.ot, span[-1])]
    if len(ticks) < 25:
        return
    diameter = s.raw["avatar_diameter_px"] * 100 / s.src["registration"]["rect"][2]
    paths = []
    for peer, team in s.teams.items():
        if team != s.teams[uid] or peer == uid:
            continue
        path = _foreground(s, surface, uid, peer, span, ticks, opening)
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
        < 2 * diameter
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


def apply_opening_group(raw, d, src):
    if not src or not d.get("frames") or not next(_windows(d["frames"]), None):
        return 0
    return repair(raw, d, src, surface=load(src, raw["frames"]))["applied_cells"]
