"""Bracket a short dropout with independent, same-round partial portraits.

Only run after confirmed observer decoy reviews. The support player is a
continuous proximity check. Neither their position nor their identity is
used as a measurement of the missing player.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist

from .trajectory_static_marks import _visible
from .trajectory_team_paths import (
    carrier_conflict,
    observer_timeline,
    valid_point,
)
from .trajectory_v2 import SPEED
from .trajectory_visual_trials import transform


def _continuous(frames, native, states, times, start, stop, barriers):
    uid = states[start]["player_uid"]
    if any(who == uid and times[start] <= t <= times[stop] for who, t in barriers):
        return False
    for i in range(start, stop + 1):
        p = states[i]
        if (
            not _visible(frames[i])
            or not _visible(native[i])
            or p["life_state"] != "alive"
            or p.get("life_segment_id") != states[start].get("life_segment_id")
            or (
                i > start
                and (
                    times[i] - times[i - 1] > 150
                    or (
                        p.get("break_before")
                        and p.get("method") != "unsupported_identity_prior"
                    )
                )
            )
            or any(
                p.get(key)
                for key in (
                    "identity_conflict",
                    "verified_displacement",
                    "verified_life_return",
                    "boundary_reason",
                    "camera_gap_estimate",
                    "position_region",
                    "position_candidates",
                    "native_neighbor_ids",
                )
            )
        ):
            return False
    return True


def _interpolate(t, stamps, points):
    j = bisect_left(stamps, t)
    if stamps[j] == t:
        return points[j]
    w = (t - stamps[j - 1]) / (stamps[j] - stamps[j - 1])
    return [x + w * (y - x) for x, y in zip(points[j - 1], points[j])]


def _supported_peer_edge(states, times, i, stop, native_tail):
    # On the last positive native portrait, the other player may be held for
    # one frame after a direct measurement. Never use a future or moving prior.
    p = states[i]
    if p.get("method") in ("v2_track_assignment", "v2_bracket"):
        return True
    if not native_tail or i != stop or i == 0 or not 0 < times[i] - times[i - 1] <= 40:
        return False
    prev = states[i - 1]
    return (
        p.get("method") == "v2_last_or_next_location"
        and p.get("position_source") == "prior_only"
        and p.get("position") == prev.get("position")
        and not p.get("observation_ids")
        and prev.get("method") == "v2_track_assignment"
        and prev.get("position_source") in ("observed", "tracked")
        and len(prev.get("observation_ids", ())) == 1
        and p.get("support_ids") == prev["observation_ids"]
    )


def _companion(timeline, raw, uid, start, stop, path, *, native_tail=False):
    frames, times, index, teams, obs, ticks, barriers = timeline
    near = []
    for slot, p in enumerate(frames[0]["players"]):
        who = p["player_uid"]
        if who == uid or teams[who] != teams[uid]:
            continue
        states = [f["players"][slot] for f in frames]
        if not _continuous(frames, raw["frames"], states, times, start, stop, barriers):
            continue
        if any(
            not _supported_peer_edge(states, times, i, stop, native_tail)
            or not valid_point(states[i].get("position"))
            or dist(xy, states[i]["position"]) > 3
            for i, xy in path.items()
        ):
            continue
        if any(
            dist(states[i]["position"], states[i - 1]["position"])
            > 1 + SPEED * (times[i] - times[i - 1])
            for i in range(start + 1, stop + 1)
        ):
            continue
        support = []
        for t in ticks[bisect_left(ticks, times[start]) :]:
            if t > times[stop]:
                break
            state = states[index[t]]
            ids = state.get("observation_ids", ())
            if state.get("identity_status") != "assigned" or len(ids) != 1:
                continue
            hits = [
                d
                for d in obs[t]["detections"]
                if d["detection_id"] == ids[0]
                and d.get("detector_score", 0) >= 0.75
                and d.get("visual_identity_scores", {}).get(who, 0) >= 0.85
                and d.get("visual_team_uid") in (None, teams[uid])
                and who not in d.get("suppressed_uids", ())
                and dist(d["center_plot"], state["position"]) <= 0.5
            ]
            if len(hits) == 1:
                support.append((t, ids[0]))
        stamps = [times[start], *(t for t, _ in support), times[stop]]
        if len(support) >= 6 and max(b - a for a, b in pairwise(stamps)) <= 600:
            near.append((who, support))
    return near[0] if len(near) == 1 else None


def _estimate(raw, source, surface, timeline, report, window_id):
    frames, times, index, teams, obs, ticks, barriers = timeline
    uid = report["uid"]
    start_hits, exit_hits = report["matches"], report["reappearance"]
    extra = report.get("native_sightings", [])
    hits = [*start_hits, *exit_hits, *extra]
    stamps = [h[0] for h in hits]
    if (
        len(start_hits) < 6
        or len(exit_hits) < 3
        or any(t not in obs for t, *_ in (*start_hits, *exit_hits))
        or any(t not in index for t in stamps)
        or (
            extra
            and (
                len(extra) < 3
                or extra[-1][0] - exit_hits[-1][0] > 100
                or any(
                    hit[1] < 0.75 or dist(hit[2], exit_hits[-1][2]) > 3 for hit in extra
                )
            )
        )
        or any(a >= b for a, b in pairwise(stamps))
        or not 500 <= exit_hits[0][0] - start_hits[-1][0] <= 2400
    ):
        return []
    points = [transform(h[2], source["registration"]) for h in hits]
    if any(not valid_point(xy) for xy in points) or any(
        dist(a, b) > SPEED * (t - s)
        for (a, b), (s, t) in zip(pairwise(points), pairwise(stamps))
    ):
        return []
    a = index[report["end_ms"]]
    start, stop = index[stamps[0]], index[stamps[-1]]
    slot = next(j for j, p in enumerate(frames[0]["players"]) if p["player_uid"] == uid)
    states = [f["players"][slot] for f in frames]
    root = states[a]
    if (
        not a < start
        or not _continuous(frames, raw["frames"], states, times, a, stop, barriers)
        or root.get("method") != "v2_track_assignment"
        or root.get("identity_status") != "assigned"
        or root.get("position_source") != "observed"
        or root.get("observation_ids") != [report["survivor_id"]]
        or not valid_point(root.get("position"))
        or root["observation_ids"][0] in report["suppressed_ids"]
        or dist(root["position"], points[0]) > 2
    ):
        return []
    if any(
        not valid_point(states[i].get("position"))
        or dist(states[i]["position"], points[0]) > 2
        for i in range(a, start)
    ):
        return []
    path = {i: _interpolate(times[i], stamps, points) for i in range(start, stop + 1)}
    if any(surface.distance_at(xy) > 0.75 for xy in path.values()):
        return []
    for t in ticks[bisect_left(ticks, times[start]) :]:
        if t > times[stop]:
            break
        if not _visible(obs[t]) or any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            or (
                d.get("visual_identity_scores", {}).get(uid, 0) >= 0.75
                and uid not in d.get("suppressed_uids", ())
                and dist(d["center_plot"], path[index[t]]) > 3
            )
            for d in obs[t]["detections"]
        ):
            return []
    companion = _companion(
        timeline, raw, uid, start, stop, path, native_tail=bool(extra)
    )
    if not companion:
        return []
    other, support = companion
    result = []
    for i, xy in path.items():
        old = states[i]
        if old.get("position") is not None:
            if (
                result
                or old.get("method") != "v2_last_or_next_location"
                or old.get("position_source") != "prior_only"
                or dist(old["position"], xy) > 1
            ):
                return []
            continue
        if old.get("method") != "unsupported_identity_prior":
            return []
        if not result and (
            not valid_point(states[i - 1].get("position"))
            or dist(states[i - 1]["position"], xy)
            > 1 + SPEED * (times[i] - times[i - 1])
        ):
            return []
        j = max(1, bisect_left(stamps, times[i]))
        nearest = min(support, key=lambda hit: abs(hit[0] - times[i]))
        new = dict(
            old,
            position=xy,
            position_source="interpolated",
            identity_status="ambiguous",
            method="partial_portrait_bracket",
            identity_candidates=[uid, other],
            predicted_peer_uid=other,
            break_before=not result,
            observation_ids=[],
            support_ids=[*root["observation_ids"], nearest[1]],
            partial_portrait_pts=[stamps[j - 1], stamps[j]],
            uncertainty={"radius_percent": 4.5},
        )
        result.append(
            dict(
                player_uid=uid, video_ms=times[i], window_id=window_id, replacement=new
            )
        )
    if result and carrier_conflict(raw, uid, result):
        return []
    return result


def propose_survivors(raw, routes, source, *, surface, reviews):
    """Only restore unknown positions between two corroborated sightings."""
    result = dict(considered=0, proposed=0, windows=[], proposals=[])
    candidates = [
        r for r in reviews if r["kind"] == "occluded_survivor" and r.get("reappearance")
    ]
    if (
        not candidates
        or surface is None
        or raw.get("minimap_team_uid")
        or routes.get("minimap_team_uid")
    ):
        return result
    timeline = observer_timeline(raw, routes)
    for report in candidates:
        window = result["considered"]
        result["considered"] += 1
        changes = _estimate(raw, source, surface, timeline, report, window)
        if not changes and report.get("native_sightings"):
            report = dict(report, native_sightings=[])
            changes = _estimate(raw, source, surface, timeline, report, window)
        if changes:
            result["proposed"] += 1
            result["proposals"].extend(changes)
        result["windows"].append(
            dict(
                player_uid=report["uid"],
                cells=len(changes),
                start_ms=report["matches"][0][0],
                end_ms=(report.get("native_sightings") or report["reappearance"])[-1][
                    0
                ],
            )
        )
    return result
