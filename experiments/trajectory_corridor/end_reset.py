"""Check whether a late interpolation uses a portrait from the next round.

The reset detector uses native centers, team colors and time only. It cannot
date events in the replay. A missing player is never awarded a teammate's
identity or detection. Only a stationary overlap with an independently
tracked teammate can supply a replacement, always marked as a prior.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist
from statistics import median

from src.vod_enrichment.trajectory_static_marks import _visible
from src.vod_enrichment.trajectory_team_paths import observer_timeline, valid_point
from src.vod_enrichment.trajectory_v2 import SPEED


def _usable(d):
    return (
        valid_point(d.get("center_plot"))
        and 0.7 <= d.get("detector_score", 0) <= 1
        and d.get("visual_team_uid") is not None
        and not any(
            d.get(k)
            for k in (
                "suppressed_uids",
                "shared_uids",
                "native_portrait_evidence",
                "native_arc_evidence",
                "casualty_evidence",
            )
        )
    )


def _cluster(points):
    """Three separate centers forming a compact group, robust to weak extras."""
    best = []
    for anchor in points:
        members = [p for p in points if dist(anchor, p) <= 9]
        if len(members) > len(best):
            best = members
    if len(best) < 3 or max(dist(x, y) for x in best for y in best) < 2:
        return None
    if len({tuple(round(v) for v in p) for p in best}) < 3:
        return None
    return [median(p[j] for p in best) for j in range(2)]


def _formation(o, teams):
    if not _visible(o):
        return None
    ds = [d for d in o["detections"] if _usable(d)]
    if len(ds) < 6:
        return None
    centers = [
        _cluster([d["center_plot"] for d in ds if d["visual_team_uid"] == u])
        for u in teams
    ]
    if not all(centers):
        return None
    a, b = centers
    if dist(a, b) < 60 or not any(
        min(x, y) < 23 and max(x, y) > 77 for x, y in zip(a, b)
    ):
        return None
    return centers


def _partial_formation(row, teams, centers):
    """A delayed portrait can leave one team a center short at the reset."""
    if not _visible(row):
        return False
    count = 0
    for team, center in zip(teams, centers):
        points = [
            d["center_plot"]
            for d in row["detections"]
            if _usable(d) and d["visual_team_uid"] == team
        ]
        if len(points) < 2 or any(dist(p, center) > 7 for p in points):
            return False
        distinct = {tuple(round(v) for v in p) for p in points}
        if len(distinct) < 2 or max(dist(x, y) for x in points for y in points) < 2:
            return False
        count += len(distinct)
    return count >= 5


def reset_boundary(observations, teams, *, include_partial=False):
    """Find both teams reappearing out of reach of the pre-reset participants."""
    teams = sorted(set(teams))
    if len(teams) != 2 or not observations:
        return None
    tail = observations[-1]["video_ms"]
    rows = [o for o in observations if o["video_ms"] >= tail - 8000]
    formations = [_formation(o, teams) for o in rows]
    for i, centers in enumerate(formations):
        if not centers or i < 3:
            continue
        t = rows[i]["video_ms"]
        start = i
        # Only backdate an independently confirmed full formation. Keep the
        # original detector's confirmation times and pre-reset novelty test.
        if include_partial:
            while (
                start > 3
                and not formations[start - 1]
                and t - rows[start - 1]["video_ms"] <= 400
                and rows[start]["video_ms"] - rows[start - 1]["video_ms"] <= 120
                and _partial_formation(rows[start - 1], teams, centers)
            ):
                start -= 1
        onset = rows[start]["video_ms"]
        previous = rows[start - 3 : start]
        if (
            onset - previous[0]["video_ms"] > 400
            or any(not _visible(o) for o in previous)
            or any(formations[start - 3 : start])
        ):
            continue

        def novel(o):
            pts = [d["center_plot"] for d in o["detections"] if _usable(d)]
            return len(pts) >= 2 and all(
                min(dist(p, c) for c in centers) > 12 for p in pts
            )

        if not all(novel(o) for o in previous):
            continue
        confirmed = []
        for row, other in zip(rows[i:], formations[i:]):
            if row["video_ms"] > t + 500 or not _visible(row):
                break
            if other and all(dist(x, y) <= 7 for x, y in zip(centers, other)):
                confirmed.append(row["video_ms"])
        if (
            len(confirmed) >= 3
            and 120 <= confirmed[-1] - t
            and all(q - p <= 225 for p, q in pairwise(confirmed))
        ):
            result = dict(
                video_ms=onset, confirmed_ms=confirmed, teams=teams, centers=centers
            )
            if start < i:
                result["partial_ms"] = [row["video_ms"] for row in rows[start:i]]
            return result
    return None


def crossings(route, raw, reset):
    """A frame adjacent to the reset may have been solved using both rounds."""
    t = reset["video_ms"]
    frames = route["frames"]
    stamps = [f["video_ms"] for f in frames]
    end = bisect_left(stamps, t)
    if end == 0 or end == len(frames) or stamps[end] != t:
        raise ValueError("Reset has no corresponding native PTS")
    source = {
        d["detection_id"]: o["video_ms"]
        for o in raw["observations"]
        for d in o["detections"]
    }
    if len(source) != sum(len(o["detections"]) for o in raw["observations"]):
        raise ValueError("Duplicate detection IDs across reset")
    result = []
    for p in frames[end - 1]["players"]:
        if p.get("method") != "v2_bracket":
            continue
        ids = p.get("support_ids", [])
        if len(ids) != 2 or not all(i in source for i in ids):
            continue
        left, right = sorted(ids, key=source.get)
        if source[left] < t <= source[right]:
            result.append(
                dict(
                    uid=p["player_uid"],
                    left=left,
                    right=right,
                    start=source[left],
                    end=source[right],
                )
            )
    return result


def _owned(frame, det, uid):
    owners = [
        p
        for p in frame["players"]
        if det["detection_id"] in p.get("observation_ids", ())
    ]
    if len(owners) != 1 or owners[0]["player_uid"] != uid:
        return False
    p = owners[0]
    return (
        p.get("method") == "v2_track_assignment"
        and p["life_state"] != "dead"
        and valid_point(p.get("position"))
        and dist(p["position"], det["center_plot"]) <= 0.5
    )


def _strong(det, uid, team):
    return (
        _usable(det)
        and det["visual_team_uid"] == team
        and det.get("visual_identity_scores", {}).get(uid, 0) >= 0.8
    )


def _overlap(timeline, entry, a, b, slot):
    frames, times, index, teams, obs, ticks, barriers = timeline
    uid = entry["uid"]
    team = teams[uid]
    start, stop = times[a], times[b]
    if stop - start > 9000 or stop - start < 1000:
        return None
    origin = frames[a]["players"][slot]["position"]
    anchors = []
    for t in ticks[bisect_left(ticks, start - 450) : bisect_left(ticks, start)]:
        f = frames[index[t]]
        p = f["players"][slot]
        if (
            not _visible(f)
            or not _visible(obs[t])
            or p["life_state"] != "alive"
            or p.get("life_segment_id")
            != frames[a]["players"][slot].get("life_segment_id")
            or p.get("break_before")
            or p.get("verified_displacement")
        ):
            return None
        for d in obs[t]["detections"]:
            if _strong(d, uid, team) and _owned(f, d, uid):
                if dist(origin, d["center_plot"]) > 1.5:
                    return None
                anchors.append((t, d["detection_id"]))
    if (
        len(anchors) < 4
        or start - anchors[-1][0] > 150
        or anchors[-1][0] - anchors[0][0] < 180
    ):
        return None
    # The other portrait must be independently visible at the merge. It
    # supplies occlusion evidence only, never an identity or a moving path.
    peers = []
    for peer in teams:
        if peer == uid or teams[peer] != team:
            continue
        hits = [
            d
            for d in obs[start]["detections"]
            if _strong(d, peer, team)
            and _owned(frames[a], d, peer)
            and dist(d["center_plot"], origin) <= 3
        ]
        if len(hits) == 1:
            peers.append(peer)
    if len(peers) != 1:
        return None
    peer = peers[0]
    if any(who in (peer, uid) and anchors[0][0] < t < stop for who, t in barriers):
        return None
    companion = next(
        i for i, p in enumerate(frames[a]["players"]) if p["player_uid"] == peer
    )
    segment = frames[a]["players"][companion].get("life_segment_id")
    coverage = []
    for i in range(a + 1, b):
        f = frames[i]
        t = times[i]
        p = f["players"][companion]
        if (
            p["life_state"] == "dead"
            or p.get("life_segment_id") != segment
            or p.get("break_before")
            or p.get("identity_conflict")
            or p.get("verified_displacement")
            or p.get("verified_life_return")
            or not valid_point(p.get("position"))
            or dist(p["position"], origin) > 3
        ):
            return None
        if t not in obs:
            continue
        ds = obs[t]["detections"]
        if any(
            _strong(d, uid, team) and dist(origin, d["center_plot"]) > 3 for d in ds
        ):
            return None
        near = [d for d in ds if _usable(d) and dist(origin, d["center_plot"]) <= 3]
        if len(near) > 1:
            return None
        if near and _strong(near[0], peer, team) and _owned(f, near[0], peer):
            coverage.append((t, near[0]["detection_id"]))
    observed = bisect_left(ticks, stop) - bisect_left(ticks, start) - 1
    if (
        len(coverage) < max(6, 0.85 * observed)
        or max(y - x for x, y in pairwise([start, *(t for t, _ in coverage), stop]))
        > 250
    ):
        return None
    return dict(peer=peer, anchors=anchors, coverage=coverage)


def _supported_span(raw, timeline, entry, reset, *, withdrawal_only=False):
    frames, times, index, teams, obs, ticks, barriers = timeline
    uid = entry["uid"]
    a, b = index[entry["start"]], index[entry["end"]]
    # An observation obtained after the reset invalidates an old bracket
    # even when the first portrait was obscured. Only the original, shorter
    # spans ending exactly at the reset can supply a replacement position.
    lag = entry["end"] - reset["video_ms"]
    if (
        not 0 <= lag <= (2000 if withdrawal_only else 0)
        or b - a < 2
        or any(v == uid and times[a] < t <= times[b] for v, t in barriers)
    ):
        return None
    slot = next(i for i, p in enumerate(frames[0]["players"]) if p["player_uid"] == uid)
    left, right = [frames[i]["players"][slot] for i in (a, b)]
    if left["life_state"] != "alive" or right["life_state"] != "unknown":
        return None
    for state, name in ((left, "left"), (right, "right")):
        if (
            state.get("method") != "v2_track_assignment"
            or state.get("observation_ids") != [entry[name]]
            or not valid_point(state.get("position"))
        ):
            return None
    destination = reset["centers"][reset["teams"].index(teams[uid])]
    if (
        dist(destination, right["position"]) > 10
        or dist(left["position"], right["position"]) < 10
        or (not withdrawal_only and times[b] - times[a] > 10000)
    ):
        return None
    for i, name, p in ((a, "left", left), (b, "right", right)):
        ds = [
            d for d in obs[times[i]]["detections"] if d["detection_id"] == entry[name]
        ]
        if (
            len(ds) != 1
            or not _owned(frames[i], ds[0], uid)
            or ds[0].get("visual_team_uid") not in (None, teams[uid])
            or uid in ds[0].get("suppressed_uids", ())
            or not valid_point(ds[0].get("center_plot"))
            or dist(ds[0]["center_plot"], p["position"]) > 0.5
        ):
            return None
    ids = {entry["left"], entry["right"]}
    for i in range(a, b + 1):
        p = frames[i]["players"][slot]
        if (
            not _visible(frames[i])
            or not _visible(raw["frames"][i])
            or (times[i] in obs and not _visible(obs[times[i]]))
            or p.get("life_segment_id") != left.get("life_segment_id")
            or p.get("life_state") not in ("alive", "unknown")
            or (i > a and (times[i] - times[i - 1] > 150 or p.get("break_before")))
            or any(
                p.get(k)
                for k in (
                    "identity_conflict",
                    "verified_life_return",
                    "verified_displacement",
                    "position_region",
                    "camera_gap_estimate",
                    "boundary_reason",
                )
            )
        ):
            return None
        if a < i < b and (
            p.get("method") != "v2_bracket"
            or not valid_point(p.get("position"))
            or p.get("identity_support_ids")
            or p.get("identity_status") != "ambiguous"
            or p.get("position_source") != "interpolated"
            or p.get("observation_ids")
            or set(p.get("support_ids", ())) != ids
        ):
            return None
    return a, b, slot


def guard(raw, route):
    """Repair only brackets proved to end in a new formation, on a private route."""
    teams = [p["team_uid"] for p in route["roster"]]
    boundary = reset_boundary(raw["observations"], teams)
    if not boundary:
        return dict(reset=None, windows=[])
    timeline = observer_timeline(raw, route)
    frames, times = timeline[:2]
    windows = []
    pending = []
    for entry in crossings(route, raw, boundary):
        record = dict(entry, action="protected")
        windows.append(record)
        interval = _supported_span(raw, timeline, entry, boundary)
        if not interval:
            continue
        a, b, slot = interval
        cover = _overlap(timeline, entry, a, b, slot)
        record.update(
            action="stationary_overlap" if cover else "withdraw",
            cover=cover,
            cells=b - a - 1,
        )
        pending.append((a, b, slot, record))
    changed = {r["uid"] for *_, r in pending}
    for a, b, slot, r in pending:
        origin = frames[a]["players"][slot]["position"]
        cover = r["cover"]
        if cover and cover["peer"] in changed:
            r.update(action="withdraw", cover=None)
            cover = None
        for i in range(a + 1, b):
            p = frames[i]["players"][slot]
            p.pop("support_ids", None)
            p.pop("identity_support_ids", None)
            if cover:
                p.update(
                    method="stationary_overlap_before_reset",
                    position=list(origin),
                    position_source="extrapolated",
                    identity_status="ambiguous",
                    identity_candidates=[r["uid"], cover["peer"]],
                    support_ids=[cover["anchors"][-1][1], r["left"]],
                    uncertainty=dict(
                        radius_percent=min(100, 2 + SPEED * (times[i] - times[a]))
                    ),
                )
            else:
                p.update(
                    method="cross_round_interpolation_withheld",
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    identity_candidates=[],
                    uncertainty=None,
                    break_before=True,
                )
        frames[b]["players"][slot]["break_before"] = True
    return dict(reset=boundary, windows=windows)
