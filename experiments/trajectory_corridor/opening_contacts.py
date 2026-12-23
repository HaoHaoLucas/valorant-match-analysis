"""Trace a moving portrait back from its first reliable separation at the opening."""

from bisect import bisect_right
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed
from .recovery_guards import portrait_evidence, relocated_players


def _candidates(evidence, tick, uid, team, near, radius, confidence):
    for d in tick["detections"]:
        xy = d.get("center_plot")
        if (
            valid_point(xy)
            and d.get("visual_team_uid") == team
            and evidence.allows(tick["video_ms"], d["detection_id"], uid)
            and 0.5 <= d.get("detector_score", 0) <= 1
            and confidence <= d.get("visual_identity_scores", {}).get(uid, 0) <= 1
            and dist(xy, near) <= radius
        ):
            yield d


def _trace(evidence, ticks, frames, rows, uid, team, b):
    """Walk backwards only through unclaimed detections. Leave ties unresolved."""
    end = frames[b]["video_ms"]
    xy = rows[b][uid]["position"]
    t = end
    track = []
    for i, tick in reversed(ticks):
        now = frames[i]["video_ms"]
        if now >= end:
            continue
        if t - now > 280:
            break
        # A duplicate is ambiguous, even if both boxes were excluded from voting.
        if any(
            evidence.records.get(d["detection_id"]) is None for d in tick["detections"]
        ):
            break
        matches = list(
            _candidates(evidence, tick, uid, team, xy, 1.4 + 0.007 * (t - now), 0.55)
        )
        if not matches:
            continue
        if len(matches) != 1:
            break
        d = matches[0]
        if any(d["detection_id"] in p["observation_ids"] for p in rows[i].values()):
            break
        xy = d["center_plot"]
        track.append((i, xy))
        t = now
    return track[::-1]


def _observations(frames, rows, uid, path):
    points = []
    for (a, x), (b, y) in pairwise(path):
        t0, t1 = frames[a]["video_ms"], frames[b]["video_ms"]
        for i in range(a, b):
            f = frames[i]
            if (
                not valid_minimap_frame(f)
                or rows[i][uid]["identity_status"] == "assigned"
            ):
                continue
            w = (f["video_ms"] - t0) / (t1 - t0)
            points.append(
                dict(
                    video_ms=f["video_ms"],
                    position=[x0 + w * (x1 - x0) for x0, x1 in zip(x, y)],
                )
            )
    return points


def _companion(evidence, frames, rows, roster, uid, b, path, ticks):
    """A stationary false portrait can remain visible after separation."""
    if (
        teleport_agent(roster[uid]["agent"])
        or not path
        or sum(r[uid]["position_source"] == "prior_only" for r in rows[:b]) < 0.75 * b
    ):
        return None
    a, x = path[0]
    # Only replace a prior if the false target survives the handoff.
    team = roster[uid]["team_uid"]
    stale = next(
        rows[i][uid]["position"]
        for i in range(b - 1, -1, -1)
        if valid_point(rows[i][uid]["position"])
    )
    if not any(
        b <= i
        and frames[i]["video_ms"] - frames[b]["video_ms"] <= 350
        and any(_candidates(evidence, tick, uid, team, stale, 2, 0.6))
        and any(
            _candidates(evidence, tick, uid, team, rows[b][uid]["position"], 3, 0.8)
        )
        for i, tick in ticks
    ):
        return None
    near = [
        v
        for v, r in roster.items()
        if v != uid
        and r["team_uid"] == roster[uid]["team_uid"]
        and valid_point(rows[a][v]["position"])
        and dist(rows[a][v]["position"], x) <= 3
    ]
    if len(near) != 1 or not _continuous(frames, rows, [near[0]], 0, b):
        return None
    v = near[0]
    if any(row[v].get("verified_displacement") for row in rows[: b + 1]):
        return None
    samples = [
        (i, rows[i][v]["position"]) for i in range(a) if valid_minimap_frame(frames[i])
    ]
    if (
        len(samples) < 10
        or any(not valid_point(p) for _, p in samples)
        or any(dist(x, y) > 1.6 for (_, x), (_, y) in pairwise(samples + path[:1]))
        or sum(bool(_observed(rows[i][v])) for i, _ in samples) < len(samples) * 0.25
    ):
        return None
    return v, samples


def proposals(raw, route, source):
    if source["map_name"].casefold() == "bind":
        return []
    frames = route["frames"]
    if not frames:
        return []
    end = frames[0]["video_ms"] + 11000
    frames = frames[: bisect_right(frames, end, key=lambda f: f["video_ms"])]
    times = [f["video_ms"] for f in frames]
    idx = {t: i for i, t in enumerate(times)}
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    roster = {p["player_uid"]: p for p in route["roster"]}
    ticks = [
        (idx[o["video_ms"]], o)
        for o in raw["observations"]
        if o["video_ms"] in idx
        and valid_minimap_frame(o)
        and valid_minimap_frame(frames[idx[o["video_ms"]]])
    ]
    evidence = portrait_evidence(raw)
    result = []
    for uid, r in roster.items():
        team = r["team_uid"]
        if not team:
            continue
        positions = [row[uid].get("position") for row in rows]
        valid = [i for i, p in enumerate(positions) if valid_point(p)]
        for a, b in pairwise(valid):
            if (
                times[b] - times[0] < 1200
                or times[b] - times[a] > 120
                or dist(positions[a], positions[b]) < 20
            ):
                continue
            if (
                not _observed(rows[b][uid])
                or rows[b][uid]["identity_status"] != "assigned"
                or times[a] - times[valid[0]] < 1000
                or any(row[uid].get("verified_displacement") for row in rows[: b + 1])
                or any(dist(positions[a], positions[i]) > 4 for i in valid if i <= a)
                or not _continuous(frames, rows, [uid], 0, b)
            ):
                continue
            post = [
                i
                for i, tick in ticks
                if b <= i
                and times[i] - times[b] <= 500
                and any(_candidates(evidence, tick, uid, team, positions[b], 3, 0.8))
            ]
            if len(post) < 3 or not _continuous(frames, rows, [uid], b, post[-1]):
                continue
            if uid in relocated_players(raw, times[0], times[post[-1]]):
                continue
            path = _trace(evidence, ticks, frames, rows, uid, team, b)
            if not path:
                continue
            guide, companion = _companion(
                evidence, frames, rows, roster, uid, b, path, ticks
            ) or (None, [])
            # Keep the unambiguous prefix of a direct assignment unchanged.
            if not companion:
                last = max(
                    (
                        i
                        for i in range(path[0][0], b)
                        if rows[i][uid]["identity_status"] == "assigned"
                    ),
                    default=-1,
                )
                path = [(i, xy) for i, xy in path if i > last]
                if len(path) < 8 or times[b] - times[path[0][0]] < 700:
                    continue
            elif guide in relocated_players(raw, times[0], times[b]):
                continue
            points = [dict(video_ms=times[i], position=list(p)) for i, p in companion]
            points.extend(_observations(frames, rows, uid, path + [(b, positions[b])]))
            if points:
                result.append(
                    dict(
                        player_uid=uid,
                        reason="opening_portrait_separation",
                        points=points,
                        unclaimed_ticks=len(path),
                        guide=guide,
                        peer_frames=len(companion),
                    )
                )
            break
    return result
