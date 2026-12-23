"""Propose offline alternatives when a long interpolation ends on an opponent."""

import argparse
from hashlib import sha256
from itertools import groupby, pairwise
from math import dist
from pathlib import Path
from statistics import mean, median

import orjson

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent


def _observed(p):
    return (
        p.get("method") == "v2_track_assignment"
        and p.get("observation_ids")
        and valid_point(p.get("position"))
    )


def _spans(frames, rows, uid, mirror):
    def bracket(i):
        p = rows[i][uid]
        return (
            p.get("method") == "v2_bracket" and p.get("identity_status") == "ambiguous"
        )

    for match, group in groupby(range(len(rows)), bracket):
        if not match:
            continue
        indices = list(group)
        a, b = indices[0] - 1, indices[-1] + 1
        if a < 0 or b >= len(rows):
            continue
        left, tip, rival = rows[a][uid], rows[b][uid], rows[b][mirror]
        if (
            not 3500 <= frames[b]["video_ms"] - frames[a]["video_ms"] <= 12000
            or not _observed(left)
            or not _observed(tip)
            or not valid_point(rival.get("position"))
            or dist(tip["position"], rival["position"]) > 2
            or dist(left["position"], tip["position"]) <= 15
        ):
            continue
        for c in range(b + 1, len(rows)):
            dt = frames[c]["video_ms"] - frames[b]["video_ms"]
            if dt > 4500:
                break
            p = rows[c][uid]
            if not p.get("observation_ids"):
                continue
            if dt < 400:
                if not _observed(p) or dist(tip["position"], p["position"]) > 2:
                    break
                continue
            if (
                p.get("identity_status") == "assigned"
                and _observed(p)
                and dist(tip["position"], p["position"]) > max(20, 7 * dt / 1000)
            ):
                yield a, b, c
            break


def _continuous(frames, rows, players, a, c):
    last = frames[a]["video_ms"]
    for i in range(a, c + 1):
        f = frames[i]
        if (
            nonlive_frame(f)
            or f.get("cut")
            or f.get("validity", {}).get("cut")
            or f["video_ms"] - last > 120
            or any(
                rows[i][u].get("life_state") not in ("alive", "unknown")
                for u in players
            )
        ):
            return False
        if not valid_minimap_frame(f):
            if i in (a, c) or not valid_minimap_frame(frames[i - 1]):
                return False
            continue
        last = f["video_ms"]
    return all(
        len(
            {
                rows[i][u].get("life_segment_id")
                for i in range(a, c + 1)
                if rows[i][u].get("life_segment_id") is not None
            }
        )
        <= 1
        for u in players
    )


def _guide(frames, rows, uid, ally, a, c):
    seen = [
        i
        for i in range(a, c + 1)
        if valid_minimap_frame(frames[i]) and _observed(rows[i][ally])
    ]
    if not seen or any(
        frames[j]["video_ms"] - frames[i]["video_ms"] >= 400
        for i, j in pairwise([a, *seen, c])
    ):
        return False
    if any(
        dist(rows[i][uid]["position"], rows[j][ally]["position"]) >= 4.5
        for i, j in ((a, seen[0]), (c, seen[-1]))
    ):
        return False
    return _continuous(frames, rows, [ally], a, c) and all(
        dist(rows[i][ally]["position"], rows[j][ally]["position"])
        <= 1.5 + 8 * (frames[j]["video_ms"] - frames[i]["video_ms"]) / 1000
        for i, j in pairwise(seen)
    )


def _occupied(frames, rows, uid, mirror, a, b, c):
    # The opposing agent must approach and leave the contested site on its
    # own track. Two labels on a single box are never sufficient evidence.
    tip = rows[b][uid]["position"]
    sides = [set(), set()]
    for i in range(a, c + 1):
        dt = frames[i]["video_ms"] - frames[b]["video_ms"]
        p = rows[i][mirror]
        if (
            100 <= abs(dt) <= 600
            and valid_minimap_frame(frames[i])
            and _observed(p)
            and p.get("identity_status") == "assigned"
            and dist(tip, p["position"]) <= 3
            and not set(p["observation_ids"]).intersection(
                rows[i][uid].get("observation_ids", ())
            )
        ):
            sides[int(dt > 0)].add(tuple(p["observation_ids"]))
    return min(map(len, sides)) >= 3 and sides[0].isdisjoint(sides[1])


def _limit_motion(points, first, last):
    """Bound motion in plot units per second including both fixed endpoints."""
    start = dict(video_ms=first[0], position=first[1])
    end = dict(video_ms=last[0], position=last[1])
    # A teammate entering or leaving the cluster can abruptly move its center.
    # Constrain in both directions so the final anchor remains reachable.
    for anchor, sequence in ((start, points), (end, reversed(points))):
        for p in sequence:
            limit = 8 * abs(p["video_ms"] - anchor["video_ms"]) / 1000
            distance = dist(p["position"], anchor["position"])
            if distance > limit:
                p["position"] = [
                    x + (y - x) * limit / distance
                    for x, y in zip(anchor["position"], p["position"])
                ]
            anchor = p
    return all(
        dist(p["position"], q["position"])
        <= 8 * (q["video_ms"] - p["video_ms"]) / 1000 + 1e-8
        for p, q in pairwise([start, *points, end])
    )


def _path(frames, rows, uid, guide, allies, a, b, c):
    centers = {}
    for i in range(a, c + 1):
        if not valid_minimap_frame(frames[i]):
            continue
        center = rows[i][guide].get("position")
        if not valid_point(center):
            return
        group = [
            p["position"]
            for u in allies
            if (p := rows[i][u]).get("life_state") in ("alive", "unknown")
            and valid_point(p.get("position"))
            and dist(center, p["position"]) < 5
        ]
        centers[i] = [mean(axis) for axis in zip(*group)]
    points = []
    for i, center in centers.items():
        if i in (a, c):
            continue
        t = frames[i]["video_ms"]
        local = [
            centers[j]
            for j in range(i - 4, i + 5)
            if j in centers and abs(frames[j]["video_ms"] - t) <= 150
        ]
        weight = min(
            1, (t - frames[a]["video_ms"]) / 1000, (frames[c]["video_ms"] - t) / 1000
        )
        anchor = rows[a if i < b else c][uid]["position"]
        pos = [
            weight * median(axis) + (1 - weight) * x
            for x, axis in zip(anchor, zip(*local))
        ]
        if dist(center, pos) > 5:
            return
        points.append(dict(video_ms=t, position=pos))
    if _limit_motion(
        points,
        (frames[a]["video_ms"], rows[a][uid]["position"]),
        (frames[c]["video_ms"], rows[c][uid]["position"]),
    ):
        return points


def proposals(route, source):
    """Produce a review sidecar without changing routes or promoting observations."""
    if source["map_id"] != route["map_uid"]:
        raise ValueError("Mismatched map")
    media = route.get("provenance", {}).get("upstream", {}).get("media_sha256")
    if media and source.get("media_sha256") != media:
        raise ValueError("Mismatched video")
    # A fast move through a portal can be real on Bind.
    if not source.get("map_name") or source["map_name"].casefold() == "bind":
        return []
    roster = {p["player_uid"]: p for p in route["roster"]}
    frames = route["frames"]
    if not frames or len(roster) != len(route["roster"]):
        return []
    rows = []
    for i, f in enumerate(frames):
        ps = {p["player_uid"]: p for p in f["players"]}
        t = _finite(f["video_ms"])
        if (
            ps.keys() != roster.keys()
            or len(ps) != len(f["players"])
            or f["round_uid"] != frames[0]["round_uid"]
            or (i and t <= frames[i - 1]["video_ms"])
        ):
            raise ValueError("Inconsistent route grid")
        rows.append(ps)
    output = []
    for uid, p in roster.items():
        agent = p.get("agent")
        if not agent or teleport_agent(agent) or not p.get("team_uid"):
            continue
        allies = [
            u
            for u, q in roster.items()
            if u != uid and q.get("team_uid") == p["team_uid"]
        ]
        rivals = [
            u
            for u, q in roster.items()
            if q.get("team_uid")
            and q["team_uid"] != p["team_uid"]
            and q.get("agent") == agent
        ]
        if len(rivals) != 1:
            continue
        mirror = rivals[0]
        for a, b, c in _spans(frames, rows, uid, mirror):
            if (
                not valid_minimap_frame(frames[b])
                or not _continuous(frames, rows, [uid, mirror], a, c)
                or not _occupied(frames, rows, uid, mirror, a, b, c)
            ):
                continue
            guides = [u for u in allies if _guide(frames, rows, uid, u, a, c)]
            if len(guides) != 1:
                continue
            guide = guides[0]
            points = _path(frames, rows, uid, guide, allies, a, b, c)
            if points:
                output.append(
                    dict(
                        player_uid=uid,
                        mirror=mirror,
                        guide=guide,
                        start_ms=frames[a]["video_ms"],
                        contested_ms=frames[b]["video_ms"],
                        end_ms=frames[c]["video_ms"],
                        points=points,
                    )
                )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("routes", "config", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    payload = args.routes.read_bytes()
    route = orjson.loads(payload)
    config = args.config.read_bytes()
    source = orjson.loads(config)["sources"][route["map_uid"]]
    result = dict(
        routes_sha256=sha256(payload).hexdigest(),
        config_sha256=sha256(config).hexdigest(),
        status="review_only",
        proposals=proposals(route, source),
    )
    with args.output.open("xb") as f:
        f.write(orjson.dumps(result))


if __name__ == "__main__":
    main()
