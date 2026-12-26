"""Offline estimates from repeated same-team portrait votes or a close escort.

Only missing native ticks are eligible. Identity scores may be low when the
portrait is occluded, so require explicit color, separation from the next
identity, and repeated stronger votes along the same path.
"""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous, _observed
from .recovery_guards import portrait_evidence, relocated_players


def _candidates(tick, uid, team, row, evidence):
    """A low absolute identity score needs explicit color and clear separation."""
    candidates = []
    if not valid_minimap_frame(tick) or len(tick["detections"]) > 12:
        return []
    for det in tick["detections"]:
        if (
            det.get("visual_team_uid") != team
            or not 0.40 <= det.get("detector_score", 0) <= 1
            or not det.get("detection_id")
            or not evidence.allows(tick["video_ms"], det["detection_id"], uid)
            or not valid_point(det.get("center_plot"))
        ):
            continue
        scores = det.get("visual_identity_scores", {})
        own = scores.get(uid, 0)
        if not 0.001 <= own <= 1 or any(
            not 0 <= v < own / 2 for u, v in scores.items() if u != uid
        ):
            continue
        if any(
            det.get("detection_id") in p.get("observation_ids", ())
            for p in row.values()
        ):
            continue
        candidates.append((det["center_plot"], own))
    return candidates


def _tracks(evidence, times):
    track = []
    for i, hit in evidence.items():
        if hit is None:
            if track:
                yield track
            track = []
            continue
        xy, score = hit
        if track:
            last, pos, _ = track[-1]
            gap = times[i] - times[last]
            if gap > 750 or dist(pos, xy) > 1 + 0.007 * gap:
                yield track
                track = []
        track.append((i, xy, score))
    if track:
        yield track


def _strong(track, times):
    support = [j for j, (_, _, score) in enumerate(track) if score >= 0.04]
    if (
        len(track) < 5
        or times[track[-1][0]] - times[track[0][0]] < 350
        or len(support) < 3
    ):
        return False
    # A weak moving portrait must refresh identity evidence. Longer gaps
    # between strong votes require a continuous, stationary detection.
    for a, b in pairwise([0, *support, len(track) - 1]):
        if times[track[b][0]] - times[track[a][0]] <= 2000:
            continue
        if a not in support or b not in support:
            return False
        if any(dist(track[a][1], xy) > 1.5 for _, xy, _ in track[a : b + 1]):
            return False
    return True


def _fill(track, times):
    points = {}
    for (i, a, _), (j, b, _) in pairwise(track):
        for k in range(i, j):
            q = (times[k] - times[i]) / (times[j] - times[i])
            points[k] = [x + (y - x) * q for x, y in zip(a, b)]
    points[track[-1][0]] = list(track[-1][1])
    return points


def _guide_paths(rows, uid, allies, fs, times, a, b, evidence):
    # Never extrapolate from a last-known location alone. Short brackets need a
    # unique observed companion touching the hidden player on both sides.
    if not a or b + 1 == len(times) or times[b] - times[a] > 3500:
        return
    ends = [rows[i][uid] for i in (a - 1, b + 1)]
    if not all(valid_point(p.get("position")) for p in ends):
        return
    valid = [i for i in range(a - 1, b + 2) if valid_minimap_frame(fs[i])]
    for ally in allies:
        if not _continuous(fs, rows, [uid, ally], a - 1, b + 1):
            continue
        path = [rows[i][ally] for i in valid]
        if any(not valid_point(p.get("position")) for p in path):
            continue
        if sum(bool(_observed(p)) for p in path) < max(3, len(path) * 0.25):
            continue
        if any(dist(p["position"], q["position"]) > 1.5 for p, q in pairwise(path)):
            continue
        if any(
            dist(rows[i][uid]["position"], rows[i][ally]["position"]) > 3.5
            for i in (a - 1, b + 1)
        ):
            continue
        if any(
            s >= 0.05 and dist(xy, rows[i][ally]["position"]) > 4
            for i, (xy, s) in evidence.items()
        ):
            continue
        yield ally, {i: list(rows[i][ally]["position"]) for i in valid if a <= i <= b}


def _grid(raw, route, source):
    if (
        raw["map_uid"] != route["map_uid"]
        or source["map_id"] != route["map_uid"]
        or raw["roster"] != route["roster"]
        or raw["provenance"] != route["provenance"]["upstream"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or route["provenance"].get("matched_replay_positions_used")
        or not source.get("media_sha256")
        or source.get("media_sha256") != raw["provenance"].get("media_sha256")
    ):
        raise ValueError("Mismatched capture")
    fs = route["frames"]
    roster = {p["player_uid"]: p for p in route["roster"]}
    times = [_finite(f["video_ms"]) for f in fs]
    rows = [{p["player_uid"]: p for p in f["players"]} for f in fs]
    ticks = raw["observations"]
    ts = [_finite(t["video_ms"]) for t in ticks]
    if (
        len(roster) != len(route["roster"])
        or len(raw["frames"]) != len(fs)
        or not set(ts).issubset(times)
        or any(t["round_uid"] != fs[0]["round_uid"] for t in ticks)
        or any(a >= b for grid in (ts, times) for a, b in pairwise(grid))
        or any(
            row.keys() != roster.keys()
            or len(row) != len(f["players"])
            or f["round_uid"] != fs[0]["round_uid"]
            or r["round_uid"] != f["round_uid"]
            or r["video_ms"] != f["video_ms"]
            for row, f, r in zip(rows, fs, raw["frames"])
        )
    ):
        raise ValueError("Inconsistent route grid")
    return roster, rows, times, ticks, ts


def proposals(raw, route, source):
    """Generate position-only review proposals, leaving life and identity unchanged."""
    fs = route["frames"]
    roster, rows, times, ticks, ts = _grid(raw, route, source)
    if not source.get("map_name") or source["map_name"].casefold() == "bind":
        return []
    evidence = portrait_evidence(raw)
    out = []
    indices = dict(zip(times, range(len(times))))
    for uid, person in roster.items():
        team = person.get("team_uid")
        if not team:
            continue
        allies = [
            u for u, p in roster.items() if u != uid and p.get("team_uid") == team
        ]

        def missing(i):
            p = rows[i][uid]
            return (
                p.get("position") is None
                and p.get("life_state") in ("alive", "unknown")
                and not nonlive_frame(fs[i])
            )

        for gap, g in groupby(range(len(fs)), missing):
            if not gap:
                continue
            ids = list(g)
            a, b = ids[0], ids[-1]
            if times[b] - times[a] < 350:
                continue
            relocated = relocated_players(
                raw, times[max(0, a - 1)], times[min(len(times) - 1, b + 1)]
            )
            if uid in relocated:
                continue
            ev = {}
            for tick in ticks[bisect_left(ts, times[a]) : bisect_right(ts, times[b])]:
                i = indices[tick["video_ms"]]
                if not valid_minimap_frame(fs[i]):
                    continue
                candidates = _candidates(tick, uid, team, rows[i], evidence)
                if len(candidates) > 1:
                    ev[i] = None  # Do not interpolate through competing detections.
                elif candidates:
                    ev[i] = candidates[0]
            guides = (
                []
                if None in ev.values()
                else list(_guide_paths(rows, uid, allies, fs, times, a, b, ev))
            )
            alternatives = []
            if len(guides) == 1 and guides[0][0] not in relocated:
                guide, path = guides[0]
                alternatives.append(("overlapping_teammate", guide, path))
            else:
                for track in _tracks(ev, times):
                    if _strong(track, times) and _continuous(
                        fs, rows, [uid], track[0][0], track[-1][0]
                    ):
                        alternatives.append(
                            ("weak_portrait_track", None, _fill(track, times))
                        )
            for reason, guide, points in alternatives:
                pts = [
                    dict(video_ms=times[i], position=xy)
                    for i, xy in points.items()
                    if valid_minimap_frame(fs[i])
                ]
                if pts:
                    out.append(
                        dict(
                            player_uid=uid,
                            start_ms=pts[0]["video_ms"],
                            end_ms=pts[-1]["video_ms"],
                            reason=reason,
                            guide=guide,
                            points=pts,
                        )
                    )
    return out
