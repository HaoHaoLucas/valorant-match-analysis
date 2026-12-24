"""Recover an unowned moving portrait when a background marker wins a shot edge."""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous, _limit_motion
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _edges(frames, rows, times, uid, surface):
    def outside(i):
        xy = rows[i][uid].get("position")
        return (
            valid_minimap_frame(frames[i])
            and valid_point(xy)
            and surface.distance_at(xy) > 1
        )

    for active, indices in groupby(range(len(rows)), outside):
        if not active:
            continue
        span = list(indices)
        a, b = span[0], span[-1]
        if not 1000 <= times[b] - times[a] <= 5000:
            continue
        # Reserve two-sided gaps for rules that can verify both endpoints.
        if b + 1 < len(rows) and valid_minimap_frame(frames[b + 1]):
            continue
        marker = rows[a][uid]["position"]
        if any(dist(rows[i][uid]["position"], marker) > 1.5 for i in span):
            continue
        if sum(bool(rows[i][uid].get("observation_ids")) for i in span) < 4:
            continue
        # A last-known location sometimes precedes the wrong assignment. Only
        # extend over a short unobserved prefix, never an earlier measurement.
        start = a
        while start and times[a] - times[start - 1] <= 3000:
            prior = rows[start - 1][uid]
            if (
                not valid_minimap_frame(frames[start - 1])
                or prior.get("position_source") != "prior_only"
                or prior.get("observation_ids")
            ):
                break
            start -= 1
        yield start, a, b, marker


def _track(raw, rows, times, index, evidence, uid, surface, start, a, b, marker):
    path = []
    votes = []
    for tick in raw["observations"]:
        t = tick["video_ms"]
        if not times[start] <= t <= times[b]:
            continue
        i = index[t]
        owners = {oid for p in rows[i].values() for oid in p.get("observation_ids", ())}
        candidates = []
        for d in tick["detections"]:
            oid = d["detection_id"]
            xy = d.get("center_plot")
            if (
                oid in owners
                or d.get("visual_team_uid") != evidence.teams[uid]
                or not evidence.allows(t, oid, uid)
                or not 0.4 <= d.get("detector_score", 0) <= 1
                or not valid_point(xy)
                or surface.distance_at(xy) > 0.55
                or dist(xy, marker) < 10
            ):
                continue
            scores = d.get("visual_identity_scores", {})
            own = scores.get(uid, 0)
            if (
                uid not in scores
                or not 0 <= own <= 1
                or any(not 0 <= v <= own for u, v in scores.items() if u != uid)
            ):
                continue
            candidates.append(
                (xy, own, max((v for u, v in scores.items() if u != uid), default=0))
            )
        if len(candidates) > 1:
            return
        if not candidates:
            continue
        xy, score, runner = candidates[0]
        if score >= 0.55 and score - runner >= 0.25:
            votes.append(t)
        path.append((i, xy))
    if (
        len(path) < 12
        or len(votes) < 5
        or votes[-1] - votes[0] < 350
        or votes[0] - times[start] > 400
        or votes[-1] < times[a]
        or times[b] - votes[-1] > 1800
        or times[path[0][0]] - times[start] > 150
        or times[b] - times[path[-1][0]] > 250
        or dist(path[0][1], path[-1][1]) < 2
    ):
        return
    return path


def _positions(path, times, rows, uid, surface, start, b, lo):
    # Hold the measured center briefly at a truncated detector grid boundary.
    samples = [(start, path[0][1])] if start != path[0][0] else []
    samples.extend(path)
    if b != path[-1][0]:
        samples.append((b, path[-1][1]))
    points = []
    for (i, x), (j, y) in pairwise(samples):
        dt = times[j] - times[i]
        if dt > 250 or dist(x, y) > 1.25 + 0.008 * dt:
            return
        for n in range(i, j):
            w = (times[n] - times[i]) / dt
            points.append(
                dict(
                    video_ms=times[n], position=[a + w * (z - a) for a, z in zip(x, y)]
                )
            )
    first = (times[start], samples[0][1])
    if lo < start and valid_point(left := rows[start - 1][uid].get("position")):
        if dist(left, first[1]) > 1.5:
            return
        first = times[start - 1], left
    last = (times[b], samples[-1][1])
    if not _limit_motion(points, first, last):
        return
    points.append(dict(video_ms=times[b], position=list(last[1])))
    if all(surface.distance_at(p["position"]) <= 0.55 for p in points):
        return points


def proposals(raw, route, source):
    """Require continuous independent observations, not a nearest-floor projection."""
    frames = route["frames"]
    if (
        not frames
        or raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    if any(
        valid_minimap_frame(f) != valid_minimap_frame(original)
        for f, original in zip(frames, raw["frames"], strict=True)
    ):
        return []
    surface = load(source, frames)
    if surface is None:
        return []
    roster, rows, times, _, _ = _grid(raw, route, source)
    index = {t: i for i, t in enumerate(times)}
    result = []
    evidence = None
    for uid, person in roster.items():
        if not person.get("team_uid"):
            continue
        for start, a, b, marker in _edges(frames, rows, times, uid, surface):
            lo = (
                start - 1 if start and valid_minimap_frame(frames[start - 1]) else start
            )
            if (
                not _continuous(frames, rows, [uid], lo, b)
                or any(
                    not valid_minimap_frame(frames[i]) or protected_player(rows[i][uid])
                    for i in range(lo, b + 1)
                )
                or uid in relocated_players(raw, times[lo], times[b])
                or not native_window(
                    raw, rows, [uid], lo, b, target=uid, output=(times[start], times[b])
                )
            ):
                continue
            if evidence is None:
                evidence = portrait_evidence(raw)
            path = _track(
                raw, rows, times, index, evidence, uid, surface, start, a, b, marker
            )
            if path:
                points = _positions(path, times, rows, uid, surface, start, b, lo)
                if points:
                    result.append(
                        dict(
                            player_uid=uid,
                            start_ms=times[start],
                            end_ms=times[b],
                            reason="unclaimed_portrait_at_shot_edge",
                            points=points,
                        )
                    )
    return result
