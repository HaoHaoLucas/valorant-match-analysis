"""Retire an isolated off-map portrait only after a compact squad reappears."""

from itertools import pairwise
from math import dist, isfinite

from .trajectory_background_squads import (
    _standalone,
    _surface_candidate,
    _safe,
    MISSING,
)
from .trajectory_branch_paths import _estimate, _REFERENCES
from .trajectory_opening_reconnect import _confirmed_return
from .trajectory_bracket_bends import _clean
from .trajectory_observer_index import _root, _allowed, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_hole_paths import _center, _middle, _knots
from .trajectory_opening_paths import _sample
from .trajectory_team_paths import valid_point
from .trajectory_teleport import teleport_agent


def windows(routes):
    fs = routes["frames"]
    for slot, p in enumerate(fs[0]["players"]):
        if p.get("method") != MISSING:
            continue
        i = next(
            (j for j, f in enumerate(fs) if f["players"][slot].get("observation_ids")),
            None,
        )
        if i is None or fs[i]["video_ms"] - fs[0]["video_ms"] > 5000:
            continue
        q = fs[i]["players"][slot]
        if (
            q.get("method") != "v2_track_assignment"
            or q.get("position_source") != "tracked"
            or q.get("identity_status") != "ambiguous"
        ):
            continue
        states = [f["players"][slot] for f in fs]
        bounds = _standalone(fs, [f["video_ms"] for f in fs], states, i)
        if not bounds:
            continue
        a, b = bounds
        if not states[a].get("break_before") or any(
            p.get("method") != MISSING or p.get("position") is not None
            for p in states[:a]
        ):
            continue
        r = next(
            (j for j in range(b + 1, len(fs)) if states[j].get("method") != MISSING),
            None,
        )
        if (
            r
            and states[r].get("boundary_reason") == "unsupported_prior_reacquisition"
            and 750 <= fs[r]["video_ms"] - fs[b]["video_ms"] <= 3000
        ):
            yield p["player_uid"], a, r, "island"


def packed_return(s, surface, u, a, r):
    matrix = s.src["registration"].get("homography")
    if (
        not isinstance(matrix, (list, tuple))
        or len(matrix) != 3
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(not isinstance(x, (int, float)) or not isfinite(x) for x in row)
            for row in matrix
        )
        or teleport_agent(s.roster[u].get("agent"))
    ):
        return
    span = s.times[a:r]
    oid = s.player(span[0], u)["support_ids"][0]
    if not _allowed(s, u, oid) or s.owners[oid] != [u]:
        return
    stamp, box = s.dets[oid]
    if (
        stamp not in span
        or s.player(stamp, u).get("observation_ids") != [oid]
        or not _ordinary(box)
        or box.get("visual_team_uid") is not None
        or box.get("named_pov_evidence")
        or _score(box, u) >= 0.5
        or box.get("detector_score", 0) >= 0.65
        or not isinstance(box.get("center_px"), (list, tuple))
        or len(box["center_px"]) != 2
        or not all(
            isinstance(x, (int, float)) and isfinite(x) for x in box["center_px"]
        )
        or not _surface_candidate(
            box, surface, s.src["registration"], 18 / s.src["avatar_diameter_px"]
        )
        or not valid_point(s.player(stamp, u).get("position"))
        or dist(box["center_plot"], s.player(stamp, u)["position"]) > 0.1
    ):
        return
    confirmed = _confirmed_return(s, u, r, box["center_plot"])
    if not confirmed:
        return
    j, anchors = confirmed
    ts = s.times[a : j + 1]
    if (
        ts[-1] - s.times[r] > 1000
        or not s.native_span(u, ts)
        or not s.continuous(ts, u, allow_tracker_break=True)
        or not _clean(s, u, s.times[r : j + 1])
        or any(
            not _safe(s.player(t, u))
            or s.player(t, u).get("native_neighbor_ids")
            or (
                s.player(t, u).get("method") == MISSING
                and (
                    s.player(t, u).get("position") is not None
                    or any(s.player(t, u).get(f) for f in _REFERENCES)
                )
            )
            for t in span
        )
    ):
        return
    if any(
        oid in p.get("native_neighbor_ids", ()) for f in s.frames for p in f["players"]
    ):
        return
    right = s.player(s.times[r], u)["position"]
    peers = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
    if len(peers) != 4 or any(
        s.player(t, v).get("life_state") != "alive"
        or not valid_point(s.player(t, v).get("position"))
        or dist(s.player(t, v)["position"], right) > 4.5
        for t in span
        for v in peers
    ):
        return
    ticks = [t for t in span if t in s.obs]
    if len(ticks) < 20:
        return
    trusted = [
        v
        for v in peers
        if _clean(s, v, ts)
        and sum(_root(s, t, v, peer=True) for t in ticks) >= 0.3 * len(ticks)
    ]
    if len(trusted) < 2:
        return
    rows = []
    for t in ticks:
        marks = [
            c
            for v in trusted
            if _root(s, t, v, peer=True)
            and (c := _center(s, surface, u, t, v, (oid,), False))
        ]
        if marks:
            rows.append(
                (t, _middle([x for x, y in marks]), [y for x, y in marks], len(marks))
            )
    if len(rows) < 0.8 * len(ticks) or sum(q[-1] > 1 for q in rows) < 0.3 * len(ticks):
        return
    path = [q for q in _knots(rows) if q[0] < s.times[r] - 250] + [
        (s.times[r], right, anchors)
    ]
    stamps = [q[0] for q in path]
    if (
        len(path) < 10
        or stamps[0] - span[0] > 200
        or any(y - x > 500 for x, y in pairwise(stamps))
    ):
        return
    changes = {}
    for t in span:
        xy, ids = _sample(path, stamps, max(t, stamps[0]))
        p = _estimate(
            s.player(t, u),
            xy,
            [*ids, *anchors],
            "moving_group_estimate",
            8,
            related=trusted,
            hold=t < stamps[0],
        )
        p["break_before"] = t == span[0]
        changes[s.index[t]] = p
    return changes
