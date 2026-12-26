"""Review a lone tracked background hit inside an occluded, stationary group.

Only direct target portraits can set the estimated position. Overlapping
same-team detections corroborate occupancy but cannot establish identity.
All original breaks survive, including the spurious reacquisition itself.
"""

from itertools import pairwise
from math import dist
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from . import portal_return
from .companion_prior import _reserved
from .fast_contact import _owned
from .mirrored_brackets import _observed
from .opening_marker import _claimed, _clear, _protected
from .physical_paths import _SPEED
from .physical_paths import _clear as _walkable
from .recovery_guards import portrait_evidence
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _direct(raw, rows, times, ev, u, i, threshold):
    if not _owned(ev, rows[i], times[i], u, threshold):
        return False
    p = rows[i][u]
    native = next(
        (q for q in raw["frames"][i]["players"] if q["player_uid"] == u), None
    )
    oid = p["observation_ids"][0]
    d = ev.detection(times[i], oid)
    return (
        native is not None
        and native.get("position_source") == p.get("position_source") == "observed"
        and native.get("identity_status") == "assigned"
        and native.get("observation_ids") == [oid]
        and native.get("position") == d["center_plot"] == p["position"]
        and _clear(raw, rows, i, oid, {u})
        and _ordinary(d)
        and d["detector_score"] >= 0.6
    )


def _anchors(raw, rows, times, ev, uid, i, step):
    """Verify three exclusive original observations close to an endpoint."""
    seen = []
    for j in range(i, len(rows) if step > 0 else -1, step):
        p = rows[j][uid]
        if abs(times[j] - times[i]) > 750 or (
            (j != i or step < 0) and (p.get("break_before") or p.get("boundary_reason"))
        ):
            return
        if (
            not valid_point(p.get("position"))
            or dist(p["position"], rows[i][uid]["position"]) > 2
        ):
            return
        if _direct(raw, rows, times, ev, uid, j, 0.8):
            seen.append(j)
            if len(seen) == 3:
                return seen


def _held(p, anchor):
    return (
        p.get("method") == "v2_last_or_next_location"
        and p.get("position") == anchor["position"]
        and p.get("position_source") == "prior_only"
        and p.get("identity_status") == "ambiguous"
        and not p.get("observation_ids")
        and p.get("support_ids") == anchor["observation_ids"]
        and not p.get("identity_support_ids")
        and not p.get("break_before")
        and not p.get("boundary_reason")
    )


def _span(raw, rows, times, ev, surface, u, i):
    """An unsupported track cannot invalidate any direct or corroborated reading."""
    p = rows[i][u]
    if (
        not _observed(p)
        or p.get("position_source") != "tracked"
        or p.get("boundary_reason") != "unsupported_prior_reacquisition"
        or not p.get("break_before")
        or len(p["observation_ids"]) != 1
        or p.get("identity_support_ids") != p["observation_ids"]
        or p.get("support_ids")
        or surface.distance_at(p["position"]) <= 1
    ):
        return
    oid = p["observation_ids"][0]
    d = ev.detection(times[i], oid)
    if (
        not d
        or not _ordinary(d)
        or not ev.allows(times[i], oid, u)
        or not _clear(raw, rows, i, oid, {u})
        or d.get("visual_team_uid") != ev.teams[u]
        or not 0.2 <= d.get("detector_score", 0) <= 0.65
        or d.get("center_plot") != p["position"]
    ):
        return
    start = i
    while start and rows[start - 1][u].get("method") == "expired_observer_prior":
        start -= 1
    a = start - 1
    while a >= 0 and rows[a][u].get("method") == "v2_last_or_next_location":
        a -= 1
    end = i + 1
    while end < len(rows) and _held(rows[end][u], p):
        end += 1
    b = end
    while b < len(rows) and rows[b][u].get("method") == "unsupported_identity_prior":
        b += 1
    if not (
        0 <= a < start < i
        and i + 1 < end < b < len(rows)
        and times[end] - times[i] <= 650
        and times[b] - times[start] <= 5500
        and times[b] - times[a] <= 11000
        and min(times[i] - times[start], times[b] - times[end]) >= 400
    ):
        return
    for j in (*range(start, i), *range(end, b)):
        q = rows[j][u]
        if (
            q.get("position") is not None
            or q.get("position_source") is not None
            or q.get("identity_status") != "unassigned"
            or q.get("observation_ids")
            or q.get("support_ids")
            or q.get("identity_support_ids")
            or q.get("boundary_reason")
            or not q.get("break_before")
        ):
            return
    left, right = rows[a][u], rows[b][u]
    if (
        not _observed(left)
        or not _observed(right)
        or not right.get("break_before")
        or right.get("boundary_reason") != "unsupported_prior_reacquisition"
        or dist(left["position"], right["position"]) > 4
        or any(surface.distance_at(q["position"]) > 0.55 for q in (left, right))
        or any(not _held(row[u], left) for row in rows[a + 1 : start])
        or dist(p["position"], right["position"]) < 20
    ):
        return
    return a, start, end, b


def _neighbors(raw, rows, times, ev, u, a, start, b, center):
    """Keep two distinct, stationary companions visible throughout the gap."""
    nearby = []
    for g, team in ev.teams.items():
        if g == u or team != ev.teams[u]:
            continue
        origin = rows[a][g].get("position")
        if not valid_point(origin) or any(
            not valid_point(row[g].get("position"))
            or dist(origin, row[g]["position"]) > 1
            or dist(center, row[g]["position"]) > 3.5
            for row in rows[a : b + 1]
        ):
            continue
        seen = [
            j for j in range(start, b + 1) if _direct(raw, rows, times, ev, g, j, 0.7)
        ]
        if len(seen) >= 12 and all(
            times[k] - times[j] <= 800 for j, k in pairwise([start, *seen, b])
        ):
            nearby.append(g)
    if len(nearby) == 2 and all(
        2 <= dist(*(row[q]["position"] for q in nearby)) <= 6 for row in rows[a : b + 1]
    ):
        return nearby


def _blocked(raw, fs, rows, times, actors, u, left, right, a, start, b, reserved):
    if portal_return._blocked(raw, fs, rows, times, actors, u, left, right, start, b):
        return True
    for j in range(left, right + 1):
        if any((q, times[j]) in reserved for q in actors):
            return True
        native = raw["frames"][j]
        for frame in (fs[j], native):
            if _protected(frame):
                return True
            for p in frame["players"]:
                if p["player_uid"] not in actors:
                    continue
                if (
                    _protected(p)
                    or p.get("identity_conflict")
                    or p.get("rejected_observation_ids")
                    or p.get("life_state") != "alive"
                ):
                    return True
                if (frame is native or p["player_uid"] != u) and (
                    p.get("break_before") or p.get("boundary_reason")
                ):
                    return True
                if frame is not native:
                    continue
                solved = rows[j][p["player_uid"]]
                if p.get("position") is not None and (
                    p["position"] != solved.get("position")
                    or p.get("observation_ids") != solved.get("observation_ids")
                ):
                    return True
                if (
                    p["player_uid"] == u
                    and a < j < b
                    and (
                        p.get("position") is not None
                        or p.get("observation_ids")
                        or p.get("support_ids")
                        or p.get("identity_support_ids")
                        or p.get("identity_status") != "unassigned"
                        or p.get("position_source") is not None
                    )
                ):
                    return True
    return any(
        _protected(tick) or any(_protected(d) for d in tick["detections"])
        for tick in raw["observations"]
        if times[left] <= tick["video_ms"] <= times[right]
    )


def _corroborated(
    rows, times, ticks, ev, surface, claimed, u, i, a, start, end, b, center
):
    """A persistent off-map impostor and an uninterrupted, occupied group."""
    markers, hits = [], []
    for j in range(a + 1, b):
        t = times[j]
        if t not in ticks:
            continue
        occupied = False
        for d in ticks[t]:
            pos = d.get("center_plot")
            oid = d["detection_id"]
            if not valid_point(pos) or not ev.allows(t, oid, u):
                continue
            if (
                surface.distance_at(pos) <= 0.55
                and dist(pos, center) > 3.5
                and _identity_vote(d, u) >= 0.5
            ):
                return
            if (
                j < start
                or oid in claimed
                or d.get("visual_team_uid") != ev.teams[u]
                or not _ordinary(d)
                or not 0.25 <= d.get("detector_score", 0) <= 1
            ):
                continue
            if dist(pos, center) <= 1.5 and surface.distance_at(pos) <= 0.55:
                occupied = True
            elif (
                j >= end
                and surface.distance_at(pos) > 1
                and dist(pos, rows[i][u]["position"]) <= 0.75
                and _identity_vote(d, u) > 0.5
            ):
                markers.append(j)
        if occupied:
            hits.append(j)
        elif j >= start:
            return
    if (
        len(set(markers)) >= 8
        and times[markers[-1]] - times[markers[0]] >= 500
        and any(i <= j < end for j in hits)
        and all(times[k] - times[j] <= 200 for j, k in pairwise([start, *hits, b]))
    ):
        return hits


def _window(raw, fs, rows, times, ticks, ev, surface, claimed, reserved, u, i):
    span = _span(raw, rows, times, ev, surface, u, i)
    if not span:
        return
    a, start, end, b = span
    before = _anchors(raw, rows, times, ev, u, a, -1)
    after = _anchors(raw, rows, times, ev, u, b, 1)
    if not before or not after:
        return
    center = [median(axis) for axis in zip(*(rows[j][u]["position"] for j in after))]
    # Test the travel budget against the last confirmed portrait, even
    # when the reacquisition on the boundary is still ambiguous.
    if (
        not _walkable(surface, center, center)
        or dist(center, rows[i][u]["position"])
        <= 3 + _SPEED * (times[after[-1]] - times[i])
        or dist(center, rows[a][u]["position"]) > 1 + _SPEED * (times[start] - times[a])
        or any(dist(rows[j][u]["position"], center) > 0.5 for j in [b, *after])
        or any(dist(rows[j][u]["position"], center) > 4 for j in before)
    ):
        return
    nearby = _neighbors(raw, rows, times, ev, u, a, start, b, center)
    if not nearby or _blocked(
        raw,
        fs,
        rows,
        times,
        {u, *nearby},
        u,
        before[-1],
        after[-1],
        a,
        start,
        b,
        reserved,
    ):
        return
    hits = _corroborated(
        rows, times, ticks, ev, surface, claimed, u, i, a, start, end, b, center
    )
    if not hits:
        return
    points = []
    for j in range(start, b):
        p = dict(video_ms=times[j], position=list(center))
        if rows[j][u].get("break_before"):
            p["break_before"] = True
        points.append(p)
    return dict(
        player_uid=u,
        guide=None,
        reason="isolated_group_marker",
        corroborating_uids=sorted(nearby),
        marker_start_ms=times[i],
        reacquired_ms=times[b],
        witness_ms=[times[j] for j in [*reversed(before), *after]],
        coverage_ticks=len(hits),
        start_ms=times[start],
        end_ms=times[b - 1],
        points=points,
    )


def proposals(raw, route, source, *, previous):
    """Return position-only estimates for isolated unsupported markers."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not route["frames"]
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    result = []
    ev = None
    for u, player in roster.items():
        if (
            not player.get("team_uid")
            or not isinstance(player.get("agent"), str)
            or not player["agent"].strip()
            or teleport_agent(player["agent"])
            or player["agent"].strip().casefold() in ("jett", "neon", "raze")
        ):
            continue
        for i in range(1, len(rows) - 1):
            if not (
                rows[i - 1][u].get("method") == "expired_observer_prior"
                and rows[i][u].get("method") == "v2_track_assignment"
                and rows[i + 1][u].get("method") == "v2_last_or_next_location"
            ):
                continue
            if ev is None:
                ev = portrait_evidence(raw)
                sf = load(source, route["frames"])
                if sf is None:
                    return []
                ticks = {
                    t["video_ms"]: t["detections"]
                    for t in obs
                    if valid_minimap_frame(t)
                }
                claimed = _claimed(raw, route)
                reserved = _reserved(previous)
            w = _window(
                raw,
                route["frames"],
                rows,
                times,
                ticks,
                ev,
                sf,
                claimed,
                reserved,
                u,
                i,
            )
            if w:
                result.append(w)
    return result
