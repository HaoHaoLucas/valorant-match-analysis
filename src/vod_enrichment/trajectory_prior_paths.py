"""Observer-only estimates for a long one-sided prior or an off-map detour."""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist

from .trajectory_opening_paths import _corroborated, _sample, _trace
from .trajectory_static_marks import _visible
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import (
    _carrier_support,
    carrier_conflict,
    nodes,
    observer_timeline,
    path_is_unique,
    solve,
    valid_point,
)
from .trajectory_v2 import SPEED


def _continuous(raw, frames, states, times, a, b, barriers, obs, ticks):
    uid = states[a]["player_uid"]
    if any(who == uid and times[a] <= t <= times[b] for who, t in barriers):
        return False
    for i in range(a, b + 1):
        p = states[i]
        if (
            not _visible(frames[i])
            or not _visible(raw["frames"][i])
            or p["life_state"] != "alive"
            or p.get("life_segment_id") != states[a].get("life_segment_id")
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or any(
                p.get(k)
                for k in (
                    "verified_life_return",
                    "verified_displacement",
                    "identity_conflict",
                    "camera_gap_estimate",
                    "native_neighbor_ids",
                )
            )
            or (i > a and times[i] - times[i - 1] > 250)
        ):
            return False
    for t in ticks[bisect_left(ticks, times[a]) : bisect_right(ticks, times[b])]:
        tick = obs[t]
        if not _visible(tick) or (
            times[a] < t < times[b]
            and any(
                d.get("named_pov_evidence", {}).get("player_uid") == uid
                for d in tick["detections"]
            )
        ):
            return False
    return True


def _reachable(states, times, a, b):
    """Check the unedited flank separately from the disputed interior."""
    if dist(states[a]["position"], states[b]["position"]) > 1 + SPEED * (
        times[b] - times[a]
    ):
        return False
    for i in range(a + 1, b + 1):
        p = states[i]
        if (
            p.get("break_before")
            or p.get("boundary_reason")
            or not valid_point(p.get("position"))
            or dist(states[i - 1]["position"], p["position"])
            > 1 + SPEED * (times[i] - times[i - 1])
        ):
            return False
    return True


def _native(p, t, obs):
    ids = p.get("observation_ids", ())
    if (
        p.get("method") != "v2_track_assignment"
        or len(ids) != 1
        or p.get("position") is None
    ):
        return None
    rows = [
        d for d in obs.get(t, {}).get("detections", ()) if d["detection_id"] == ids[0]
    ]
    if len(rows) != 1 or dist(rows[0]["center_plot"], p["position"]) > 0.5:
        return None
    return rows[0]


def _strong(p, t, obs, surface):
    d = _native(p, t, obs)
    uid = p["player_uid"]
    if not d or uid in d.get("suppressed_uids", ()):
        return False
    votes = d.get("visual_identity_scores", {})
    return (
        d.get("detector_score", 0) >= 0.7
        and votes.get(uid, 0) >= 0.8
        and votes[uid] > max((v for u, v in votes.items() if u != uid), default=0)
        and not d.get("shared_uids")
        and surface.distance_at(p["position"]) <= 0.75
    )


def _valid_region(old, uid, xy):
    region = old.get("position_region")
    return not region or (
        old.get("position") is None
        and region.get("player_uid") == uid
        and region.get("method") == "named_hud_and_minimap_spike"
        and region.get("hud_badge_score", 0) >= 0.63
        and region.get("evidence_ids")
        and valid_point(region.get("center"))
        and 0 < region.get("radius_percent", 0) <= 8
        and dist(region["center"], xy) <= region["radius_percent"]
    )


def _cohort(raw, timeline, states, a, b, surface, report, *, opening):
    frames, times, index, teams, obs, ticks, _ = timeline
    uid = states[b]["player_uid"]
    rows = [
        obs[t]
        for t in ticks[bisect_left(ticks, times[a]) : bisect_left(ticks, times[b])]
    ]
    path = _trace(rows, times[b], states[b], teams, uid, surface, frames, index)
    pts = [p[0] for p in path]
    if (
        not rows
        or len(path) < 3
        or len(path) - 1 < 0.8 * len(rows)
        or any(t - s > 250 for s, t in pairwise(pts))
        or sum(p[-1] >= 2 for p in path) < 0.65 * len(path)
    ):
        return {}
    report.update(ticks=len(rows), hits=len(path) - 1)
    badges = _corroborated(raw, frames, index, path, pts, teams, uid, False, report)
    if opening:
        if not badges:
            return {}
    elif (
        max(report["direct"].values(), default=0) < 0.9 * len(path)
        or pts[0] - times[a] > 250
        or dist(path[0][1], states[a]["position"]) > 3
    ):
        return {}
    result = {}
    for i in range(a, b):
        if times[i] < pts[0]:
            continue
        xy, ids = _sample(path, pts, times[i])
        if opening:
            # Limit the contribution of the crowd as the first native fix approaches.
            w = min(1, (times[b] - times[i]) / 1000)
            xy = [y + w * (x - y) for x, y in zip(xy, states[b]["position"])]
            ids = list(dict.fromkeys(ids + states[b]["observation_ids"]))
        result[i] = xy, ids
    report["support"] = "crowd"
    return result


def _carrier(raw, timeline, states, a, b, surface, report):
    frames, times, index, teams, obs, ticks, _ = timeline
    inside = ticks[bisect_right(ticks, times[a]) : bisect_left(ticks, times[b])]
    if not inside:
        return {}
    uid = states[a]["player_uid"]
    width = obs[inside[0]].get("roi_px", [0, 0, 0])[2]
    diameter = raw.get("avatar_diameter_px", 0) * 100 / width if width else 0
    if not 0 < diameter <= 8:
        return {}

    def edge(i):
        return times[i], [
            (states[i]["position"], states[i]["observation_ids"][0], uid, True)
        ]

    layers = [edge(a)]
    for t in inside:
        quality = {
            d["detection_id"]: d.get("detector_score", 0) for d in obs[t]["detections"]
        }
        options = nodes(obs[t], frames[index[t]], teams[uid], teams, uid)
        layers.append(
            (
                t,
                [
                    n
                    for n in options
                    if n[2] is None
                    and quality[n[1]] >= 0.5
                    and surface.distance_at(n[0]) <= 0.75
                ],
            )
        )
    layers.append(edge(b))
    path = solve(layers)
    if (
        len(path) < 0.9 * len(layers)
        or len(path) < 3
        or any(y[0] - x[0] > 250 for x, y in pairwise(path))
        or not path_is_unique(layers, path, diameter, uid, obs, teams, inside, report)
    ):
        return {}
    knots = [(t, xy, [did]) for t, xy, did, _, _ in path]
    pts = [p[0] for p in knots]
    points = {i: _sample(knots, pts, times[i]) for i in range(a + 1, b)}
    shifts = [
        dist(states[i]["position"], xy)
        for i, (xy, _) in points.items()
        if states[i].get("position")
    ]
    if not shifts:
        return {}
    report.update(
        far_fraction=sum(v > diameter for v in shifts) / len(shifts),
        max_delta=max(shifts),
        hits=len(path),
        ticks=len(layers),
    )
    if not _carrier_support(
        raw, path, obs, frames, index, uid, teams[uid], diameter, report
    ):
        return {}
    report["support"] = "named_carrier"
    return points


def _changes(raw, states, times, mask, points, uid, surface, window, opening):
    if not mask or not set(mask) <= points.keys():
        return []
    positions = {i: xy for i, (xy, _) in points.items()}
    if any(
        surface.distance_at(xy) > 0.75 or not _valid_region(states[i], uid, xy)
        for i, xy in positions.items()
    ):
        return []
    if carrier_conflict(
        raw,
        uid,
        [
            dict(video_ms=times[i], replacement=dict(position=xy))
            for i, xy in positions.items()
        ],
    ):
        return []
    if max(dist(states[i]["position"], positions[i]) for i in mask) < 10:
        return []
    for i in mask:
        for j in (i - 1, i + 1):
            if j < 0 or j >= len(times) or states[max(i, j)].get("break_before"):
                continue
            neighbor = positions[j] if j in mask else states[j].get("position")
            if (
                neighbor is not None
                and dist(positions[i], neighbor)
                > SPEED * abs(times[i] - times[j]) + 1e-6
            ):
                return []
    proposals = []
    for i in sorted(mask):
        old = states[i]
        new = dict(old)
        retire_measurements(old, new)
        xy, ids = points[i]
        new.update(
            position=xy,
            support_ids=ids,
            identity_candidates=[uid],
            method="opening_crowd_estimate" if opening else "offmap_reacquisition",
            position_source="extrapolated" if opening else "interpolated",
            uncertainty={"radius_percent": 6.0},
        )
        proposals.append(
            dict(video_ms=times[i], player_uid=uid, window_id=window, replacement=new)
        )
    return proposals


def _opening(raw, timeline, states, measured, surface, report):
    frames, times, _, _, obs, ticks, barriers = timeline
    b = measured[0]
    if not 3500 <= times[b] - times[0] <= 12000 or not _native(
        states[b], times[b], obs
    ):
        return []
    a = next((i for i in range(b) if states[i]["life_state"] == "alive"), None)
    mask = {i for i in range(b) if states[i].get("position")}
    if (
        a is None
        or not mask
        or min(mask) < a
        or times[b] - times[min(mask)] < 3000
        or surface.distance_at(states[b]["position"]) > 0.75
        or any(
            states[i].get("method") != "v2_last_or_next_location"
            or states[i].get("position_source") != "prior_only"
            or states[i].get("observation_ids")
            or states[i].get("support_ids") != states[b]["observation_ids"]
            for i in mask
        )
    ):
        return []
    after = [
        i
        for i in measured
        if times[i] - times[b] <= 300
        and _strong(states[i], times[i], obs, surface)
        and dist(states[i]["position"], states[b]["position"]) <= 2
        and _reachable(states, times, b, i)
    ]
    if len(after) < 2 or not _continuous(
        raw, frames, states, times, a, after[1], barriers, obs, ticks
    ):
        return []
    uid = states[b]["player_uid"]
    report.update(player_uid=uid, start_ms=times[a], end_ms=times[b])
    points = _cohort(raw, timeline, states, a, b, surface, report, opening=True)
    return _changes(raw, states, times, mask, points, uid, surface, 0, True)


def _offmap(raw, timeline, states, measured, surface, out):
    frames, times, _, _, obs, ticks, barriers = timeline
    uid = states[0]["player_uid"]

    def outside(i):
        return surface.distance_at(states[i]["position"])

    for eligible, run in groupby(
        range(len(measured)), lambda n: outside(measured[n]) > 1
    ):
        if not eligible:
            continue
        entries = list(run)
        if len(entries) > 4 or not entries[0] or entries[-1] + 1 == len(measured):
            continue
        inside = [measured[n] for n in entries]
        a, b = measured[entries[0] - 1], measured[entries[-1] + 1]
        if (
            max(outside(i) for i in inside) <= 3
            or times[b] - times[a] > 6000
            or times[inside[-1]] - times[inside[0]] > 1000
            or dist(states[a]["position"], states[b]["position"]) > 10
            or max(outside(a), outside(b)) > 0.75
            or any(not _native(states[i], times[i], obs) for i in (a, b))
            or min(
                dist(states[i]["position"], states[j]["position"])
                for i in inside
                for j in (a, b)
            )
            < 15
        ):
            continue
        dets = [_native(states[i], times[i], obs) for i in inside]
        if any(
            not d
            or any(
                d.get(k)
                for k in (
                    "shared_uids",
                    "named_pov_evidence",
                    "native_arc_evidence",
                    "casualty_evidence",
                )
            )
            or "pov_uids" in d
            for d in dets
        ):
            continue
        if not _continuous(raw, frames, states, times, a, b, barriers, obs, ticks):
            continue
        left = [
            i
            for i in measured
            if 0 <= times[a] - times[i] <= 1500
            and _strong(states[i], times[i], obs, surface)
            and _reachable(states, times, i, a)
        ]
        right = [
            i
            for i in measured
            if 0 <= times[i] - times[b] <= 1500
            and _strong(states[i], times[i], obs, surface)
            and _reachable(states, times, b, i)
        ]
        if not right:
            continue
        rec = dict(
            player_uid=uid,
            start_ms=times[a],
            end_ms=times[b],
            status="insufficient_support",
        )
        window = len(out["windows"])
        out["windows"].append(rec)
        rejected = {d["detection_id"] for d in dets}
        mask = set(inside) | {
            i
            for i in range(a + 1, b)
            if states[i].get("position")
            and rejected.intersection(states[i].get("support_ids", ()))
        }
        if left and _continuous(
            raw, frames, states, times, left[-1], right[0], barriers, obs, ticks
        ):
            points = _carrier(raw, timeline, states, a, b, surface, rec)
        elif len(right) >= 2 and _continuous(
            raw, frames, states, times, a, right[1], barriers, obs, ticks
        ):
            points = _cohort(raw, timeline, states, a, b, surface, rec, opening=False)
        else:
            continue
        changes = _changes(
            raw, states, times, mask, points, uid, surface, window, False
        )
        if changes:
            rec.update(status="proposed")
            out["proposals"].extend(changes)


def propose_prior_paths(raw, routes, *, surface, _timeline=None):
    """Only revise existing coordinates. Missing positions and regions stay missing."""
    start = dict(windows=[], proposals=[])
    detours = dict(windows=[], proposals=[])
    result = {"opening-priors": start, "offmap-paths": detours}
    if surface is None or any(
        r.get("minimap_team_uid") is not None for r in (raw, routes)
    ):
        return result
    timeline = _timeline or observer_timeline(raw, routes)
    frames = timeline[0]
    for slot in range(len(frames[0]["players"])):
        states = [f["players"][slot] for f in frames]
        measured = [
            i
            for i, p in enumerate(states)
            if p.get("position") and p.get("observation_ids")
        ]
        if not measured:
            continue
        rec = {}
        changes = _opening(raw, timeline, states, measured, surface, rec)
        if rec:
            rec["status"] = "proposed" if changes else "insufficient_support"
            for p in changes:
                p["window_id"] = len(start["windows"])
            start["windows"].append(rec)
            start["proposals"].extend(changes)
        _offmap(raw, timeline, states, measured, surface, detours)
    for report in result.values():
        report.update(
            considered=len(report["windows"]),
            proposed=sum(row["status"] == "proposed" for row in report["windows"]),
        )
    return result
