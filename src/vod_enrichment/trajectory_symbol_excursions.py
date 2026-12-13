"""Reject a closed excursion onto weak, stationary marks in a continuous live view."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_team_paths import (
    _updates,
    carrier_conflict,
    nodes,
    observer_timeline,
    path_is_unique,
    solve,
)
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED


def _cluster(indices, states, times, detections, surface):
    """A high portrait score alone is not a strong center detection."""
    if not indices:
        return None
    center = [median(states[i]["position"][axis] for i in indices) for axis in (0, 1)]
    radius = max(dist(states[i]["position"], center) for i in indices)
    if radius > 0.5:
        return None
    scores = []
    confident = 0
    for i in indices:
        p = states[i]
        if len(p["observation_ids"]) != 1:
            return None
        did = p["observation_ids"][0]
        if p.get("method") == "native_portrait_evidence" and did.startswith(
            "portrait:"
        ):
            continue
        entry = detections.get(did)
        if (
            not entry
            or entry[0] != times[i]
            or p.get("method")
            not in ("v2_track_assignment", "native_portrait_evidence")
        ):
            return None
        d = entry[1]
        if (
            d.get("named_pov_evidence")
            or d.get("shared_uids")
            or d.get("native_arc_evidence")
            or "pov_uids" in d
            or "detector_score" not in d
            or dist(d["center_plot"], center) > 0.5
        ):
            return None
        scores.append(d["detector_score"])
        confident += (
            p.get("identity_status") == "assigned"
            and d.get("visual_identity_scores", {}).get(p["player_uid"], 0) >= 0.8
        )
    if not scores or median(scores) > 0.55:
        return None
    duration = times[indices[-1]] - times[indices[0]]
    off_map = surface.distance_at(center) > 3
    if not off_map and (
        len(scores) < 20 or duration < 5000 or confident >= 0.75 * len(scores)
    ):
        return None
    return dict(
        center=center,
        radius=radius,
        duration_ms=duration,
        native=len(scores),
        detector_median=median(scores),
        off_map=bool(off_map),
    )


def _windows(states, times, detections, surface):
    measured = [
        i
        for i, p in enumerate(states)
        if p.get("position")
        and p.get("observation_ids")
        and p.get("position_source") in ("observed", "tracked")
    ]
    jumps = [
        (a, b)
        for a, b in pairwise(measured)
        if dist(states[a]["position"], states[b]["position"])
        > max(15, 1 + SPEED * (times[b] - times[a]))
    ]
    for j, (a, _) in enumerate(jumps):
        for n in range(j + 1, min(j + 4, len(jumps))):
            b = jumps[n][1]
            if not 5000 <= times[b] - times[a] <= 45000:
                continue
            if dist(states[a]["position"], states[b]["position"]) > 14:
                continue
            if any(
                states[i].get("method") != "v2_track_assignment"
                or surface.distance_at(states[i]["position"]) > 1.5
                for i in (a, b)
            ):
                continue
            groups = []
            for (_, left), (right, _) in pairwise(jumps[j : n + 1]):
                indices = measured[
                    bisect_left(measured, left) : bisect_right(measured, right)
                ]
                group = _cluster(indices, states, times, detections, surface)
                if not group:
                    break
                groups.append(group)
            if len(groups) == n - j and any(
                g["duration_ms"] >= 5000 and g["native"] >= 20 for g in groups
            ):
                yield a, b, groups


def _blocked(states, times, frames, raw, a, b):
    for i in range(a, b + 1):
        p = states[i]
        if (
            not valid_minimap_frame(frames[i])
            or not valid_minimap_frame(raw["frames"][i])
            or p.get("life_state") != "alive"
            or p.get("position") is None
            or p.get("life_segment_id") != states[a].get("life_segment_id")
            or p.get("verified_displacement")
            or p.get("verified_life_return")
            or p.get("identity_conflict")
            or p.get("position_region")
            or p.get("camera_gap_estimate")
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or (
                i > a
                and p.get("break_before")
                and p.get("boundary_reason") != "unsupported_prior_reacquisition"
            )
            or (i > a and times[i] - times[i - 1] > MAX_SAMPLE_GAP)
            or p.get("method")
            not in (
                "v2_bracket",
                "v2_last_or_next_location",
                "v2_track_assignment",
                "native_portrait_evidence",
            )
        ):
            return True
    return False


def _anchored(states, times, frames, raw, a, b, ticks, obs, barriers):
    """Require a reachable independent measurement on a continuous flank."""
    uid = states[a]["player_uid"]
    for edge, step in ((a, -1), (b, 1)):
        i = edge + step
        while 0 <= i < len(times) and abs(times[i] - times[edge]) <= 2000:
            p = states[i]
            if (
                p.get("identity_status") == "assigned"
                and p.get("method") == "v2_track_assignment"
                and p.get("observation_ids")
                and p.get("position")
                and p["position_source"] in ("observed", "tracked")
                and dist(states[edge]["position"], p["position"])
                <= 1 + SPEED * abs(times[i] - times[edge])
            ):
                lo, hi = sorted([edge, i])
                if not (
                    _blocked(states, times, frames, raw, lo, hi)
                    or any(
                        frames[j].get("cut")
                        or raw["frames"][j].get("cut")
                        or (j > lo and states[j].get("break_before"))
                        for j in range(lo, hi + 1)
                    )
                    or any(u == uid and times[lo] < t <= times[hi] for u, t in barriers)
                    or any(
                        obs[t].get("cut") or not valid_minimap_frame(obs[t])
                        for t in ticks[
                            bisect_left(ticks, times[lo]) : bisect_right(
                                ticks, times[hi]
                            )
                        ]
                    )
                ):
                    return True
            i += step
    return False


def retire_measurements(old, new):
    """Keep an exact record of retired observations without assigning their IDs elsewhere."""
    new.pop("identity_support_ids", None)
    new.pop("navigation", None)
    new.update(identity_status="ambiguous", observation_ids=[])
    if old.get("observation_ids"):
        new["rejected_observation_ids"] = list(old["observation_ids"])


def propose_excursions(raw, routes, *, surface, _timeline=None):
    reports, proposals = [], []
    result = dict(windows=reports, proposals=proposals)
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return result
    frames, times, index, teams, obs, ticks, barriers = _timeline or observer_timeline(
        raw, routes
    )
    detections = {
        d["detection_id"]: (t, d) for t in ticks for d in obs[t]["detections"]
    }
    for slot, member in enumerate(frames[0]["players"]):
        uid = member["player_uid"]
        states = [frame["players"][slot] for frame in frames]
        for a, b, clusters in _windows(states, times, detections, surface):
            start, end = times[a], times[b]
            report = dict(
                player_uid=uid,
                start_ms=start,
                end_ms=end,
                clusters=clusters,
                status="boundary",
            )
            reports.append(report)
            inside = ticks[bisect_right(ticks, start) : bisect_left(ticks, end)]
            if (
                not inside
                or _blocked(states, times, frames, raw, a, b)
                or not _anchored(states, times, frames, raw, a, b, ticks, obs, barriers)
                or any(u == uid and start < t <= end for u, t in barriers)
                or any(
                    obs[t].get("cut") or not valid_minimap_frame(obs[t])
                    for t in ticks[bisect_left(ticks, start) : bisect_right(ticks, end)]
                )
            ):
                continue
            width = obs[inside[0]].get("roi_px", [0, 0, 0])[2]
            diameter = raw.get("avatar_diameter_px", 0) * 100 / width if width else 0
            if not 0 < diameter <= 8:
                continue

            def edge(i):
                return (
                    times[i],
                    [
                        (
                            states[i]["position"],
                            states[i]["observation_ids"][0],
                            uid,
                            True,
                        )
                    ],
                )

            layers = [edge(a)]
            for t in inside:
                options = nodes(obs[t], frames[index[t]], teams[uid], teams, uid)
                layers.append(
                    (
                        t,
                        [
                            v
                            for v in options
                            if v[2] != uid and surface.distance_at(v[0]) <= 1.5
                        ],
                    )
                )
            layers.append(edge(b))
            path = solve(layers)
            report.update(
                status="insufficient_support", ticks=len(layers), hits=len(path)
            )
            if len(path) < 0.9 * len(layers) or len(path) < 3:
                continue
            samples = path[1:-1]
            unclaimed = sum(
                owner is None
                and not any(
                    did in p.get("observation_ids", ())
                    for p in frames[index[t]]["players"]
                )
                for t, _, did, owner, _ in samples
            )
            crowd = sum(node[4] for node in samples) / len(samples)
            quality = median(
                detections[node[2]][1].get("detector_score", 0) for node in samples
            )
            report.update(unclaimed=unclaimed, crowd=crowd, detector_median=quality)
            witnesses = set()
            for t, _, did, owner, _ in samples:
                if owner is not None or any(
                    did in p.get("observation_ids", ())
                    for p in frames[index[t]]["players"]
                ):
                    continue
                det = detections[did][1]
                votes = det.get("visual_identity_scores", {})
                if (
                    det.get("detector_score", 0) >= 0.75
                    and not det.get("shared_uids")
                    and votes.get(uid, 0) >= 0.65
                    and votes[uid]
                    > max((v for u, v in votes.items() if u != uid), default=0)
                ):
                    witnesses.add(t)
            report["witnesses"] = len(witnesses)
            if (
                unclaimed < 0.5 * len(samples)
                or crowd < 0.75
                or quality < 0.75
                or len(witnesses) < 2
            ):
                continue
            if not path_is_unique(
                layers, path, diameter, uid, obs, teams, inside, report
            ):
                continue
            changes = _updates(
                states, times, index, path, a, b, len(reports) - 1, surface
            )
            if not changes:
                report["status"] = "off_map"
                continue
            for change in changes:
                old = states[index[change["video_ms"]]]
                state = change["replacement"]
                retire_measurements(old, state)
                state.update(
                    method="stationary_excursion_bracket",
                    position_source="interpolated",
                )
            if carrier_conflict(raw, uid, changes):
                report["status"] = "carrier_conflict"
                continue
            report["status"] = "proposed"
            proposals.extend(changes)
    result["considered"] = len(reports)
    result["proposed"] = sum(rec["status"] == "proposed" for rec in reports)
    return result
