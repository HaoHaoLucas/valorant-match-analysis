"""Review two distant switches to a duplicate portrait using a single continuous track.

The detector can see two copies of an agent for several seconds. A locally
confident assignment can then be inconsistent with *both* surrounding tracks.
Only suggest positions. No observation ownership, life or identity state changes.
"""

from collections import defaultdict
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _limit_motion


def _tracks(raw, route, source):
    frames = route["frames"]
    roster = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    if (
        not source.get("media_sha256")
        or raw["provenance"].get("media_sha256") != source["media_sha256"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or raw["provenance"] != route["provenance"]["upstream"]
        or raw["map_uid"] != route["map_uid"]
        or source["map_id"] != route["map_uid"]
        or raw["roster"] != route["roster"]
        or len(roster) != len(raw["roster"])
        or len(raw["frames"]) != len(frames)
    ):
        raise ValueError("Mismatched capture")
    times = []
    rows = []
    for f, r in zip(frames, raw["frames"]):
        t = _finite(f["video_ms"])
        row = {p["player_uid"]: p for p in f["players"]}
        if (
            r["round_uid"] != f["round_uid"]
            or f["round_uid"] != frames[0]["round_uid"]
            or t != r["video_ms"]
            or (times and times[-1] >= t)
            or row.keys() != roster.keys()
            or len(row) != len(f["players"])
        ):
            raise ValueError("Inconsistent native grid")
        times.append(t)
        rows.append(row)

    indices = {t: i for i, t in enumerate(times)}
    tracks = defaultdict(list)
    last = -1
    for obs in raw["observations"]:
        i = indices.get(_finite(obs["video_ms"]))
        if i is None or i <= last or obs["round_uid"] != frames[i]["round_uid"]:
            raise ValueError("Mismatched detector grid")
        last = i
        if not valid_minimap_frame(obs) or not valid_minimap_frame(frames[i]):
            continue
        owners = defaultdict(set)
        for uid, player in rows[i].items():
            for key in player.get("observation_ids", ()):
                owners[key].add(uid)
        for det in obs["detections"]:
            scores = det.get("visual_identity_scores", {})
            uid = max(scores, key=scores.get, default=None)
            xy = det.get("center_plot")
            key = det.get("detection_id")
            if (
                not key
                or not roster.get(uid)
                or det.get("visual_team_uid") != roster[uid]
                or not 0.65 <= det.get("detector_score", 0) <= 1
                or not 0.75 <= scores[uid] <= 1
                or any(v > scores[uid] - 0.25 for u, v in scores.items() if u != uid)
                or not valid_point(xy)
                or owners[key] - {uid}
            ):
                continue
            p = rows[i][uid]
            anchor = (
                owners[key] == {uid}
                and p.get("position_source") == "observed"
                and p.get("identity_status") == "assigned"
                and valid_point(p.get("position"))
                and dist(p["position"], xy) <= 1
            )
            tracks[uid].append((i, xy, anchor))
    return times, rows, tracks


def _connected(raw, frames, times, rows, uid, a, d):
    # A solver break from a vacated prior is allowed. A real recording cut,
    # change of life or independent displacement signal vetoes the whole span.
    if any(
        ev.get("player_uid") == uid
        and ev["video_ms"] >= times[a]
        and ev.get("previous_video_ms", ev["video_ms"]) <= times[d]
        for field in ("visual_relocations", "possible_visual_relocations")
        for ev in raw.get(field, ())
    ):
        return False
    # Detector segment counters also advance for unrelated deaths.
    # Check cuts and the target's life on the native grid instead.
    for tick in raw["observations"]:
        if times[a] <= tick["video_ms"] <= times[d]:
            if not valid_minimap_frame(tick):
                return False
    segments = set()
    for i in range(a, d + 1):
        p = rows[i][uid]
        native = next(
            (q for q in raw["frames"][i]["players"] if q["player_uid"] == uid), None
        )
        if (
            native is None
            or native.get("life_state") not in ("alive", "unknown")
            or native.get("verified_displacement")
            or not valid_minimap_frame(frames[i])
            or not valid_minimap_frame(raw["frames"][i])
            or (i > a and times[i] - times[i - 1] > 120)
            or p.get("life_state") not in ("alive", "unknown")
            or p.get("verified_displacement")
        ):
            return False
        for state in (p, native):
            if state.get("life_segment_id") is not None:
                segments.add(state["life_segment_id"])
    return len(segments) <= 1


def _alternative(times, track, a, b, c, d, left, site, right):
    # Intersect the two reachability cones and discard the distant stationary
    # copy. Multiple remaining centers on the same tick make ownership unclear.
    path = {a: left, d: right}
    stationary = set()
    for i, xy, direct in track:
        if not a < i < d:
            continue
        if dist(site, xy) <= 3:
            stationary.add(i)
        elif direct:
            return
        elif dist(xy, left) <= 1.5 + 0.008 * (times[i] - times[a]) and dist(
            xy, right
        ) <= 1.5 + 0.008 * (times[d] - times[i]):
            if i in path:
                return
            path[i] = xy
    both = stationary.intersection(path)
    if (
        sum(i < b for i in both) < 3
        or sum(i > c for i in both) < 3
        or sum(b <= i <= c for i in both) < 4
        or len(path) < (times[d] - times[a]) / 250
    ):
        return
    points = []
    for i, j in pairwise(sorted(path)):
        dt = times[j] - times[i]
        if dt > 2500 or dist(path[i], path[j]) > 1.5 + 0.008 * dt:
            return
        for k in range(max(i, a + 1), j):
            w = (times[k] - times[i]) / dt
            pos = [x + w * (y - x) for x, y in zip(path[i], path[j])]
            points.append(dict(video_ms=times[k], position=pos))
    if _limit_motion(points, (times[a], left), (times[d], right)):
        return points, len(both)


def _supported(times, rows, uid, anchors, i, side):
    center = rows[i][uid]["position"]
    return (
        sum(
            0 < side * (times[j] - times[i]) <= 500
            and dist(center, rows[j][uid]["position"]) <= 3
            for j in set(anchors)
        )
        >= 2
    )


def proposals(raw, route, source):
    """Offer changes only for a duplicated identity with two implausible jumps."""
    times, rows, tracks = _tracks(raw, route, source)
    if not source.get("map_name") or source["map_name"].casefold() == "bind":
        return []
    out = []
    for uid, track in tracks.items():
        anchors = [i for i, _, direct in track if direct]
        jumps = [
            (i, j)
            for i, j in pairwise(anchors)
            if dist(rows[i][uid]["position"], rows[j][uid]["position"])
            > max(14, 0.008 * (times[j] - times[i]))
        ]
        windows = []
        for (a, b), (c, d) in pairwise(jumps):
            left, site, last, right = (rows[i][uid]["position"] for i in (a, b, c, d))
            if (
                times[d] - times[a] > 20000
                or times[c] - times[b] < 500
                or dist(site, last) > 3
                or dist(left, right) > 0.008 * (times[d] - times[a])
                or not _supported(times, rows, uid, anchors, a, -1)
                or not _supported(times, rows, uid, anchors, d, 1)
                or not _connected(raw, route["frames"], times, rows, uid, a, d)
            ):
                continue
            evidence = _alternative(times, track, a, b, c, d, left, site, right)
            if evidence:
                points, votes = evidence
                windows.append(
                    dict(
                        player_uid=uid,
                        reason="duplicate_portrait_excursion",
                        start_ms=times[a],
                        end_ms=times[d],
                        duplicate_ticks=votes,
                        points=points,
                    )
                )
        for i, window in enumerate(windows):
            if i and windows[i - 1]["end_ms"] > window["start_ms"]:
                continue
            if i + 1 < len(windows) and windows[i + 1]["start_ms"] < window["end_ms"]:
                continue
            out.append(window)
    return out
