"""Propose positions for an opening pinned to a static background detection.

An apparent jump away from the map edge is insufficient. The original video
must also show either a stationary portrait before and after the occlusion,
or an overlapping group separating into individually observed portraits.
Never transfer detection ownership or edit the captured observations.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from . import portal_return
from .companion_prior import _reserved
from .fast_contact import _owned
from .mirrored_brackets import _observed
from .physical_paths import _repair
from .recovery_guards import portrait_evidence
from .surface_companion import _identity_vote as vote
from .weak_observation import _fill, _grid


def _protected(record):
    return record.get("human_confirmed") or protected_player(record)


def _blocked(raw, frames, rows, times, actors, u, last, b, reserved):
    """Check both streams including the evidence after reacquisition."""
    if portal_return._blocked(raw, frames, rows, times, actors, u, 0, last, 0, b):
        return True
    for i in range(last + 1):
        if any((q, times[i]) in reserved for q in actors):
            return True
        for frame in (frames[i], raw["frames"][i]):
            if _protected(frame):
                return True
            for p in frame["players"]:
                if p["player_uid"] not in actors:
                    continue
                if (
                    _protected(p)
                    or p.get("identity_conflict")
                    or p.get("rejected_observation_ids")
                ):
                    return True
                # The solved target has its own checked marker boundary. All
                # native or companion discontinuities remain hard exclusions.
                if (frame is raw["frames"][i] or p["player_uid"] != u) and (
                    p.get("break_before") or p.get("boundary_reason")
                ):
                    return True
    return any(
        _protected(tick) or any(_protected(d) for d in tick["detections"])
        for tick in raw["observations"]
        if times[0] <= tick["video_ms"] <= times[last]
    )


def _claimed(raw, route):
    return {
        oid
        for stream in (raw["frames"], route["frames"])
        for frame in stream
        for p in frame["players"]
        for key in ("observation_ids", "support_ids", "identity_support_ids")
        for oid in p.get(key, ())
    }


def _clear(raw, rows, i, oid, allowed):
    return not any(
        oid in p.get("observation_ids", ()) and p["player_uid"] not in allowed
        for p in (*rows[i].values(), *raw["frames"][i]["players"])
    )


def _confirm_exit(raw, rows, times, ev, u, b):
    """Confirm the post-break track on ordinary detections with no rival owner."""
    right = rows[b][u]
    if (
        not _observed(right)
        or not right.get("break_before")
        or len(right["observation_ids"]) != 1
    ):
        return
    # The first recovered center can still be shared with a teammate.
    # Require a valid vote at that center and independent readings afterward.
    oid = right["observation_ids"][0]
    d = ev.detection(times[b], oid)
    if (
        not d
        or not _ordinary(d)
        or not ev.allows(times[b], oid, u)
        or d.get("visual_team_uid") != ev.teams[u]
        or d.get("center_plot") != right["position"]
        or vote(d, u) < 0.65
        or not 0.5 <= d.get("detector_score", 0) <= 1
    ):
        return
    seen = []
    for i in range(b, len(rows)):
        p = rows[i][u]
        if (
            times[i] - times[b] > 1200
            or i > b
            and (p.get("break_before") or p.get("boundary_reason"))
        ):
            return
        if not _observed(p):
            continue
        d = portal_return._owned(rows[i], times[i], u, ev)
        if (
            not d
            or not _ordinary(d)
            or d["center_plot"] != p["position"]
            or not _clear(raw, rows, i, d["detection_id"], {u})
        ):
            continue
        if vote(d, u) >= 0.65 and 0.65 <= d.get("detector_score", 0) <= 1:
            seen.append(i)
        if len(seen) >= 4:
            if times[seen[0]] - times[b] <= 250 and all(
                dist(rows[j][u]["position"], right["position"]) <= 3 for j in seen
            ):
                return i
            return


def _old(raw, rows, times, ev, surface, u, b):
    """All the off-map positions must belong to one continuous static track."""
    center = rows[b - 1][u]["position"]
    if surface.distance_at(center) < 3:
        return
    a = None
    detections = 0
    for i in range(b):
        p = rows[i][u]
        xy = p.get("position")
        if not valid_point(xy) or p.get("boundary_reason"):
            return
        if dist(xy, center) > 1:
            if (
                a is not None
                or surface.distance_at(xy) > 0.55
                or p.get("identity_status") != "ambiguous"
                or p.get("break_before")
                or p.get("position_source")
                not in ("prior_only", "interpolated", "group_shared")
                or p.get("method")
                not in (
                    "v2_track_assignment",
                    "v2_last_or_next_location",
                    "v2_bracket",
                    "v2_visible_team_group",
                )
            ):
                return
            continue
        if a is None:
            a = i
        if surface.distance_at(xy) < 2 or i > a and p.get("break_before"):
            return
        if _observed(p):
            if len(p["observation_ids"]) != 1:
                return
            d = ev.detection(times[i], p["observation_ids"][0])
            if (
                not d
                or not _ordinary(d)
                or d.get("center_plot") != xy
                or not ev.allows(times[i], d["detection_id"], u)
                or not _clear(raw, rows, i, d["detection_id"], {u})
            ):
                return
            detections += 1
        elif p.get("method") not in ("v2_bracket", "v2_last_or_next_location") or p.get(
            "observation_ids"
        ):
            return
    if a is not None and detections >= 8 and times[b] - times[a] >= 1500:
        return a


def _native(raw, rows, times, ev, surface, u, b):
    """Separate original readings at the static artifact from usable anchors."""
    observed = []
    marker_observed = False
    for i in range(b):
        p = next(q for q in raw["frames"][i]["players"] if q["player_uid"] == u)
        ids = p.get("observation_ids", ())
        if not ids and p.get("position") is None:
            if p.get("identity_status") == "assigned":
                return
            continue
        if (
            len(ids) != 1
            or p.get("identity_status") != "assigned"
            or p.get("position_source") != "observed"
            or not valid_point(p.get("position"))
        ):
            return
        d = ev.detection(times[i], ids[0])
        if (
            not d
            or not _ordinary(d)
            or d.get("center_plot") != p["position"]
            or not ev.allows(times[i], ids[0], u)
        ):
            return
        if (
            surface.distance_at(p["position"]) >= 2
            and dist(p["position"], rows[b - 1][u]["position"]) <= 1
        ):
            if not _clear(raw, rows, i, ids[0], {u}):
                return
            marker_observed = True
            continue
        if not (
            d.get("visual_team_uid") == ev.teams[u]
            and vote(d, u) >= 0.8
            and 0.6 <= d.get("detector_score", 0) <= 1
            and surface.distance_at(p["position"]) <= 0.55
        ):
            return
        observed.append((i, p["position"], ids[0]))
    return observed, marker_observed


def _stationary(raw, rows, times, ev, u, b, anchors, allies):
    """Preserve the independently measured prefix. Only close a short occlusion."""
    end = rows[b][u]["position"]
    if (
        len(anchors) < 6
        or anchors[0][0] != 0
        or times[b] - times[anchors[-1][0]] > 4000
    ):
        return
    if any(dist(p, end) > 1.5 for i, p, oid in anchors):
        return
    if sum(_clear(raw, rows, i, oid, {u}) for i, p, oid in anchors) < 6:
        return
    # Three observation periods at 14.985 Hz span 200.2 ms.
    if any(times[j] - times[i] > 201 for (i, *_), (j, *_) in pairwise(anchors)):
        return
    guides = []
    for q in allies:
        if any(
            not valid_point(r[q].get("position"))
            or dist(r[q]["position"], end) > 2.25
            or r[q].get("boundary_reason")
            or r[q].get("break_before")
            for r in rows[: b + 1]
        ):
            continue
        seen = [i for i in range(b) if _owned(ev, rows[i], times[i], q)]
        if len(seen) >= 8 and all(
            times[j] - times[i] <= 600
            for i, j in pairwise(
                [anchors[-1][0], *[i for i in seen if i >= anchors[-1][0]], b]
            )
        ):
            guides.append(q)
    if len(guides) == 1:
        if not all(_clear(raw, rows, i, oid, {u, guides[0]}) for i, p, oid in anchors):
            return
        return [*anchors, (b, end, None)], set(guides), len(anchors)


def _prefix(raw, rows, times, ev, u, a, anchors, allies):
    """Identify whose portrait was shared before the spurious jump."""
    if not a or not rows[a][u].get("break_before") or times[a] - times[0] > 4000:
        return
    valid = []
    for q in allies:
        if any(
            not valid_point(r[q].get("position"))
            or dist(r[q]["position"], r[u]["position"]) > 2
            for r in rows[:a]
        ):
            continue
        if sum(_owned(ev, rows[i], times[i], q) for i in range(a)) < 6:
            continue
        if any(
            oid not in rows[i][q].get("observation_ids", ())
            or not _clear(raw, rows, i, oid, {u, q})
            for i, _, oid in anchors
        ):
            continue
        ids = [
            (i, oid)
            for i, r in enumerate(rows[:a])
            for oid in r[u].get("observation_ids", ())
        ]
        if len(ids) >= 6 and all(
            oid in rows[i][q].get("observation_ids", ())
            and _clear(raw, rows, i, oid, {u, q})
            and ev.allows(times[i], oid, q)
            and _ordinary(ev.detection(times[i], oid))
            for i, oid in ids
        ):
            valid.append(q)
    if len(valid) == 1:
        return valid[0]


def _cluster(raw, rows, times, ticks, ev, surface, u, a, b, anchors, allies, claimed):
    """Require two separate groups: a borrowed portrait and a plausible exit.

    One companion in the exit group stays put. The other moves away and
    exposes a third sequence of free centers leading to the target.
    """
    prefix = _prefix(raw, rows, times, ev, u, a, anchors, allies)
    if not prefix:
        return
    end = rows[b][u]["position"]
    near = [
        q
        for q in allies - {prefix}
        if all(
            valid_point(r[q].get("position"))
            and dist(r[q]["position"], end) <= 8
            and not r[q].get("break_before")
            and not r[q].get("boundary_reason")
            for r in rows[: b + 1]
        )
    ]
    if len(near) != 2:
        return
    g, h = near
    joined = [i for i in range(b) if rows[i][g]["position"] == rows[i][h]["position"]]
    if (
        not joined
        or joined[0] != 0
        or times[joined[-1]] - times[0] < 1500
        or any(
            dist(r[g]["position"], r[h]["position"]) > 2 for r in rows[: joined[-1] + 1]
        )
    ):
        return
    if (
        sum(
            rows[i][q].get("method") == "v2_visible_team_group"
            for q in near
            for i in joined
        )
        < 12
    ):
        return
    for q in near:
        if sum(_owned(ev, rows[i], times[i], q) for i in range(joined[-1], b)) < 12:
            return
    stable = [
        q
        for q in near
        if all(
            dist(r[q]["position"], rows[0][q]["position"]) < 2.5 for r in rows[: b + 1]
        )
    ]
    if len(stable) != 1:
        return
    g = stable[0]
    h = next(q for q in near if q != g)
    duplicates = []
    exit_run = []
    for i in range(b):
        t = times[i]
        for d in ticks.get(t, ()):
            oid = d["detection_id"]
            p = d.get("center_plot")
            if not (
                _ordinary(d)
                and d.get("visual_team_uid") == ev.teams[u]
                and valid_point(p)
                and 0.45 <= d.get("detector_score", 0) <= 1
                and surface.distance_at(p) <= 0.55
                and oid not in claimed
                and ev.allows(t, oid, u)
            ):
                continue
            if dist(p, end) > 9:
                if vote(d, u) > 0.5:
                    return
                continue
            if (
                vote(d, g) >= 0.8
                and ev.allows(t, oid, g)
                and dist(p, rows[i][g]["position"]) <= 2
            ):
                if not exit_run:
                    if duplicates and duplicates[-1][0] == i:
                        return
                    duplicates.append((i, p, oid))
            elif (
                d["detector_score"] >= 0.65
                and (vote(d, h) > 0 or vote(d, u) >= 0.5)
                and times[b] - t <= 2000
                and dist(p, rows[i][h]["position"]) <= 4
            ):
                if (exit_run and exit_run[-1][0] == i) or (
                    duplicates and duplicates[-1][0] == i
                ):
                    return
                exit_run.append((i, p, oid))
    if (
        len(duplicates) < 8
        or duplicates[0][0] == 0
        or len(exit_run) < 6
        or times[duplicates[-1][0]] - times[duplicates[0][0]] < 2000
        or times[exit_run[0][0]] - times[duplicates[-1][0]] > 1500
        or times[b] - times[exit_run[-1][0]] > 150
        or any(
            vote(ev.detection(times[i], oid), u) < 0.5 for i, p, oid in exit_run[-2:]
        )
    ):
        return
    if any(times[j] - times[i] > 650 for (i, *_), (j, *_) in pairwise(exit_run)):
        return
    # Estimate only a spatial path while two silhouettes are merged. Require
    # the independent track to emerge and lead into the confirmed portrait.
    return (
        [(0, rows[0][g]["position"], None), *duplicates, *exit_run, (b, end, None)],
        {g, h, prefix},
        len(duplicates) + len(exit_run),
    )


def _also_visible(rows, times, ticks, ev, u, b, last):
    """The old image artifact must still fire next to an independently read exit."""
    center = rows[b - 1][u]["position"]
    count = 0
    for i in range(b, last + 1):
        right = portal_return._owned(rows[i], times[i], u, ev)
        if not right or not _ordinary(right) or vote(right, u) < 0.8:
            continue
        if any(
            _ordinary(d)
            and vote(d, u) >= 0.8
            and ev.allows(times[i], d["detection_id"], u)
            and d.get("visual_team_uid") == ev.teams[u]
            and valid_point(d.get("center_plot"))
            and dist(d["center_plot"], center) <= 1
            for d in ticks.get(times[i], ())
        ):
            count += 1
    return count >= 3


def _window(raw, fs, rows, times, ticks, ev, surface, u, b, reservations, claimed):
    if surface.distance_at(rows[b][u]["position"]) > 0.55:
        return
    first = _old(raw, rows, times, ev, surface, u, b)
    if first is None:
        return
    last = _confirm_exit(raw, rows, times, ev, u, b)
    if last is None or _blocked(raw, fs, rows, times, {u}, u, last, b, reservations):
        return
    native = _native(raw, rows, times, ev, surface, u, b)
    if native is None:
        return
    anchors, marker_observed = native
    # A machine assignment on the marker must be contradicted directly:
    # the same static match persists beside the recovered portrait.
    if marker_observed or any(
        rows[i][u].get("method") == "v2_track_assignment"
        and rows[i][u].get("position_source") == "observed"
        and rows[i][u].get("identity_status") == "assigned"
        for i in range(first, b)
    ):
        if not _also_visible(rows, times, ticks, ev, u, b, last):
            return
    if any(
        surface.distance_at(rows[i][u]["position"]) > 0.55
        for i in range(b, last + 1)
        if valid_point(rows[i][u].get("position"))
    ):
        return
    allies = {q for q, t in ev.teams.items() if t == ev.teams[u] and q != u}
    if first:
        route = _cluster(
            raw, rows, times, ticks, ev, surface, u, first, b, anchors, allies, claimed
        )
    else:
        for i in range(b):
            for d in ticks.get(times[i], ()):
                if (
                    d["detection_id"] not in claimed
                    and d.get("visual_team_uid") in (None, ev.teams[u])
                    and vote(d, u) >= 0.65
                    and d.get("detector_score", 0) >= 0.4
                    and valid_point(d.get("center_plot"))
                    and surface.distance_at(d["center_plot"]) <= 0.55
                    and dist(d["center_plot"], rows[b][u]["position"]) > 3
                ):
                    return
        route = _stationary(raw, rows, times, ev, u, b, anchors, allies)
    if not route:
        return
    track, actors, hits = route
    if _blocked(raw, fs, rows, times, {u, *actors}, u, last, b, reservations):
        return
    original = list(_fill(track, times).values())
    path = _repair(surface, times[: b + 1], original)
    if not path:
        return
    xy = path[0]
    if not first and any(xy[i] != p for i, p, _ in anchors):
        return
    if any(dist(p, xy[i]) > 1 for i, p, _ in track):
        return
    points = []
    for i, pos in enumerate(xy[:b]):
        point = dict(video_ms=times[i], position=list(pos))
        if rows[i][u].get("break_before"):
            point["break_before"] = True
        points.append(point)
    return dict(
        player_uid=u,
        guide=None if first else next(iter(actors)),
        corroborating_uids=sorted(actors),
        marker_start_ms=times[first],
        reacquired_ms=times[b],
        confirmed_ms=times[last],
        witness_ms=[times[i] for i, _, oid in track if oid is not None],
        reason="opening_group_exit" if first else "opening_marker_stationary",
        start_ms=times[0],
        end_ms=times[b - 1],
        measured_ticks=hits,
        points=points,
    )


def proposals(raw, route, source, *, previous):
    """Return review windows only for uninterrupted, unreserved openings."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not route["frames"]
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    out = []
    ev = None
    for u, player in roster.items():
        if (
            not player.get("team_uid")
            or not player.get("agent")
            or teleport_agent(player["agent"])
        ):
            continue
        for b in range(1, len(rows)):
            if times[b] - times[0] > 12500:
                break
            left = rows[b - 1][u].get("position")
            right = rows[b][u].get("position")
            if not (
                rows[b][u].get("boundary_reason") == "unsupported_prior_reacquisition"
                and valid_point(left)
                and valid_point(right)
                and dist(left, right) >= 20
            ):
                continue
            if ev is None:
                ev = portrait_evidence(raw)
                sf = load(source, route["frames"])
                if sf is None:
                    return []
                reservations = _reserved(previous)
                claimed = _claimed(raw, route)
                ticks = {
                    t["video_ms"]: t["detections"]
                    for t in obs
                    if valid_minimap_frame(t)
                }
            w = _window(
                raw,
                route["frames"],
                rows,
                times,
                ticks,
                ev,
                sf,
                u,
                b,
                reservations,
                claimed,
            )
            if w:
                out.append(w)
    return out
