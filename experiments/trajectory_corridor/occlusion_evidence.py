"""Review-only hypotheses for missing portraits and short HUD impostors."""

from bisect import bisect_left, bisect_right
from itertools import groupby
from math import dist
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed, _path


def _runs(indices, predicate):
    for selected, group in groupby(indices, predicate):
        if selected:
            seq = list(group)
            yield seq[0], seq[-1]


def _score(det, uid):
    return det.get("visual_identity_scores", {}).get(uid, 0)


def _residual(tick, uid, team, threshold):
    return [
        d
        for d in tick["detections"]
        if d.get("visual_team_uid") in (None, team)
        and d.get("detector_score", 0) >= 0.4
        and valid_point(d.get("center_plot"))
        and _score(d, uid) >= threshold
    ]


def _mix(x, y, w):
    return [a * (1 - w) + b * w for a, b in zip(x, y)]


def _companions(rows, allies, start, end, left, right, radius):
    for u in allies:
        track = [row[u] for row in rows[start : end + 1]]
        if (
            all(valid_point(p.get("position")) for p in (track[0], track[-1]))
            and dist(track[0]["position"], left) <= radius
            and dist(track[-1]["position"], right) <= radius
            and sum(bool(_observed(p)) for p in track) >= len(track) / 4
        ):
            yield u


def _islands(frames, rows, uid, team, allies, window):
    """A brief false assignment in an overcrowded HUD can persist as a prior."""
    seen = [i for i, row in enumerate(rows) if _observed(row[uid])]
    ts = [frames[i]["video_ms"] for i in seen]
    for j in range(1, len(seen) - 1):
        if ts[j] - ts[j - 1] < 600:
            continue
        k = bisect_right(ts, ts[j] + 350)
        if k == len(seen) or ts[k] - ts[k - 1] < 600 or ts[k] - ts[j - 1] > 3400:
            continue
        a, b, c = seen[j - 1], seen[j], seen[k]
        left, tip, right = [rows[i][uid]["position"] for i in (a, b, c)]
        if (
            dist(left, right) > 2.5
            or min(dist(left, tip), dist(right, tip)) < 12
            or any(dist(tip, rows[i][uid]["position"]) > 2 for i in seen[j:k])
            or min(len(rows[i][uid].get("identity_support_ids", ())) for i in (a, c))
            < 5
            or not _continuous(frames, rows, [uid], a, c)
        ):
            continue
        guides = list(_companions(rows, allies, a, c, left, right, 3))
        if len(guides) != 1 or not _continuous(frames, rows, guides, a, c):
            continue
        ticks = window(ts[j], ts[k - 1])
        if len(ticks) < 2 or any(len(t["detections"]) <= 12 for t in ticks):
            continue
        if not all(
            sum(
                dist(d["center_plot"], tip) < 8
                for d in t["detections"]
                if valid_point(d.get("center_plot"))
            )
            >= 4
            for t in ticks
        ):
            continue
        pts = []
        for i in range(b, c):
            if not valid_minimap_frame(frames[i]):
                continue
            p = rows[i][uid]
            if (
                p.get("method")
                not in ("v2_track_assignment", "v2_bracket", "v2_last_or_next_location")
                or not valid_point(p.get("position"))
                or dist(tip, p["position"]) > 2
            ):
                break
            t = frames[i]["video_ms"]
            pts.append(
                dict(
                    video_ms=t,
                    position=_mix(left, right, (t - ts[j - 1]) / (ts[k] - ts[j - 1])),
                )
            )
        else:
            yield a, c, "crowded_hud_return", guides[0], pts


def _stationary(frames, rows, uid, team, allies, window):
    times = [f["video_ms"] for f in frames]
    for a, b in _runs(
        range(len(rows)),
        lambda i: rows[i][uid].get("method") == "unsupported_identity_prior",
    ):
        if not 1000 <= times[b] - times[a] <= 5000 or times[a] - times[0] > 1500:
            continue
        c = next((i for i in range(b + 1, len(rows)) if _observed(rows[i][uid])), None)
        if (
            c is None
            or times[c] - times[b] > 600
            or rows[c][uid]["identity_status"] != "assigned"
        ):
            continue
        end = rows[c][uid]["position"]
        guides = list(_companions(rows, allies, a, c, end, end, 2.5))
        if len(guides) != 1 or not _continuous(frames, rows, [uid, *guides], a, c):
            continue
        ally = guides[0]
        track = [row[ally].get("position") for row in rows[a : b + 1]]
        if any(not valid_point(x) or dist(x, end) > 2.5 for x in track):
            continue
        center = [median(axis) for axis in zip(*track)]
        if any(dist(x, center) > 1.5 for x in track):
            continue
        ticks = window(times[a], times[b])
        if any(
            dist(d["center_plot"], center) > 3
            for tick in ticks
            for d in _residual(tick, uid, team, 0.5)
        ):
            continue

        def hits(t, score):
            return sum(
                any(
                    dist(d["center_plot"], center) <= 1.5
                    for d in _residual(tick, uid, team, score)
                )
                for tick in ticks
                if abs(tick["video_ms"] - t) < 800
            )

        if hits(times[a], 0.2) < 3 or hits(times[b], 0.5) < 2:
            continue
        if (
            all(p[uid].get("position") is None for p in rows[a : b + 1])
            and rows[b][uid]["life_state"] == "alive"
        ):
            yield (
                a,
                c,
                "stationary_overlap",
                ally,
                [
                    dict(video_ms=times[i], position=center)
                    for i in range(a, b + 1)
                    if rows[i][uid]["life_state"] == "alive"
                    and valid_minimap_frame(frames[i])
                ],
            )


def _convoy(frames, rows, uid, team, allies, window):
    times = [f["video_ms"] for f in frames]
    seen = [i for i, row in enumerate(rows) if _observed(row[uid])]
    for a, c in zip(seen, seen[1:]):
        if not 5500 <= times[c] - times[a] <= 12000:
            continue
        interior = [i for i in range(a + 1, c) if valid_minimap_frame(frames[i])]
        if not interior or not _continuous(frames, rows, [uid], a, c):
            continue
        methods = [k for k, _ in groupby(rows[i][uid].get("method") for i in interior)]
        if methods != ["v2_last_or_next_location", "expired_observer_prior"]:
            continue
        left, right = [rows[i][uid]["position"] for i in (a, c)]
        if any(
            rows[i][uid]["identity_status"] != "assigned"
            or len(rows[i][uid].get("identity_support_ids", ())) < 4
            for i in (a, c)
        ):
            continue
        if not 5 <= dist(left, right) <= 0.004 * (times[c] - times[a]):
            continue
        guides = list(_companions(rows, allies, a, c, left, right, 3))
        if len(guides) != 1 or not _continuous(frames, rows, guides, a, c):
            continue
        u = guides[0]
        path = {i: rows[i][u].get("position") for i in [a, *interior, c]}
        if any(not valid_point(p) for p in path.values()):
            continue
        if any(
            dist(path[i], path[j]) > 1.5 + 0.006 * (times[j] - times[i])
            for i, j in zip(path, list(path)[1:])
        ):
            continue
        close = sum(
            any(
                v != u
                and valid_point(row[v].get("position"))
                and dist(row[v]["position"], path[i]) <= 5
                for v in allies
            )
            for i in interior
            for row in [rows[i]]
        )
        if close < len(interior) * 0.75:
            continue
        ticks = window(times[a], times[c])
        if (
            sum(
                any(
                    dist(d["center_plot"], right) < 2
                    for d in _residual(tick, uid, team, 0.1)
                )
                for tick in ticks
                if times[c] - tick["video_ms"] <= 1000
            )
            < 4
        ):
            continue
        if any(
            dist(d["center_plot"], path[i]) > 4
            for tick in ticks
            if (i := bisect_left(times, tick["video_ms"])) in path
            for d in _residual(tick, uid, team, 0.5)
        ):
            continue
        # A stale prior can remain frozen for several seconds before it expires.
        # Rebuild both parts of this run to prevent a jump at the expiry boundary.
        pts = _path(frames, rows, uid, u, allies, a, (a + c) // 2, c)
        if pts:
            yield a, c, "moving_overlap", u, pts


def _terminal(frames, rows, uid, team, allies, window):
    """Only follow an unclaimed, team-coloured track with repeated identity votes."""
    times = [f["video_ms"] for f in frames]

    def empty(i):
        p = rows[i][uid]
        return (
            p.get("position") is None
            and p.get("method") is None
            and p.get("life_state") == "alive"
        )

    for a, b in _runs(range(len(rows)), empty):
        if (
            a == 0
            or b + 1 == len(rows)
            or rows[b + 1][uid].get("life_state") != "dead"
            or not 600 <= times[b] - times[a] <= 2000
            or not _continuous(frames, rows, [uid], a, b)
        ):
            continue
        track = []
        for tick in window(times[a] - 500, times[b]):
            t = tick["video_ms"]
            i = bisect_left(times, t)
            if times[i] != t or not valid_minimap_frame(frames[i]):
                continue
            others = [
                rows[i][u] for u in allies if rows[i][u].get("life_state") != "dead"
            ]
            if not others or any(not valid_point(p.get("position")) for p in others):
                continue
            options = [
                d
                for d in tick["detections"]
                if d.get("visual_team_uid") == team
                and d.get("detector_score", 0) >= 0.4
                and valid_point(d.get("center_plot"))
                and all(dist(d["center_plot"], p["position"]) > 5 for p in others)
            ]
            if len(options) == 1:
                if track and t - track[-1][0] > 210:
                    break
                track.append((t, options[0]))
        if len(track) < 8 or any(
            t2 - t1 > 210
            or dist(p["center_plot"], q["center_plot"]) > 1 + 0.006 * (t2 - t1)
            for (t1, p), (t2, q) in zip(track, track[1:])
        ):
            continue
        votes = [
            t
            for t, p in track
            if _score(p, uid) > 0.3
            and all(
                _score(p, uid) > v + 0.2
                for u, v in p["visual_identity_scores"].items()
                if u != uid
            )
        ]
        if (
            not votes
            or not min(votes) < times[a] <= max(votes)
            or not _continuous(frames, rows, [uid], bisect_left(times, track[0][0]), b)
        ):
            continue
        pts = []
        for (t1, p), (t2, q) in zip(track, track[1:]):
            for i in range(max(a, bisect_left(times, t1)), bisect_left(times, t2)):
                if valid_minimap_frame(frames[i]):
                    pts.append(
                        dict(
                            video_ms=times[i],
                            position=_mix(
                                p["center_plot"],
                                q["center_plot"],
                                (times[i] - t1) / (t2 - t1),
                            ),
                        )
                    )
        if pts:
            yield a, b, "unclaimed_team_track", None, pts


def proposals(raw, route, source):
    """Keep the original life/identity states. Return hypotheses for offline review."""
    if (
        raw["map_uid"] != route["map_uid"]
        or source["map_id"] != route["map_uid"]
        or raw["roster"] != route["roster"]
        or raw["provenance"] != route["provenance"]["upstream"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or not source.get("media_sha256")
        or source.get("media_sha256") != raw["provenance"].get("media_sha256")
    ):
        raise ValueError("Mismatched capture")
    if not source.get("map_name") or source["map_name"].casefold() == "bind":
        return []
    frames = route["frames"]
    if not frames:
        return []
    roster = {p["player_uid"]: p for p in route["roster"]}
    times = [_finite(f["video_ms"]) for f in frames]
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    ticks = raw["observations"]
    ts = [_finite(t["video_ms"]) for t in ticks]
    if (
        len(roster) != len(route["roster"])
        or any(tick["round_uid"] != frames[0]["round_uid"] for tick in ticks)
        or not set(ts).issubset(times)
        or len(raw["frames"]) != len(frames)
        or any(
            r["round_uid"] != f["round_uid"] or r["video_ms"] != f["video_ms"]
            for r, f in zip(raw["frames"], frames)
        )
        or any(
            row.keys() != roster.keys()
            or len(row) != len(f["players"])
            or f["round_uid"] != frames[0]["round_uid"]
            for row, f in zip(rows, frames)
        )
        or any(b <= a for grid in (times, ts) for a, b in zip(grid, grid[1:]))
    ):
        raise ValueError("Inconsistent route grid")

    def window(a, b):
        return [
            t
            for t in ticks[bisect_left(ts, a) : bisect_right(ts, b)]
            if valid_minimap_frame(t)
        ]

    out = []
    for uid, p in roster.items():
        team = p.get("team_uid")
        if not team or not p.get("agent"):
            continue
        allies = [
            u for u, q in roster.items() if u != uid and q.get("team_uid") == team
        ]
        rules = [_convoy, _terminal]
        if not teleport_agent(p["agent"]):
            rules.extend((_islands, _stationary))
        for rule in rules:
            for a, c, reason, guide, points in rule(
                frames, rows, uid, team, allies, window
            ):
                if not points or any(
                    v.get("player_uid") == uid
                    and times[a] <= v.get("video_ms", -1) <= times[c]
                    for field in ("visual_relocations", "possible_visual_relocations")
                    for v in raw.get(field, ())
                ):
                    continue
                out.append(
                    dict(
                        player_uid=uid,
                        start_ms=times[a],
                        end_ms=times[c],
                        reason=reason,
                        guide=guide,
                        points=points,
                    )
                )
    return out
