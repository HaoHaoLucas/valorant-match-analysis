"""Recover an uninterrupted stationary portrait during a remote background jump."""

from itertools import groupby, pairwise
from math import dist
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous, _limit_motion
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _excursions(rows, times, uid, surface):
    def remote(i):
        pos = rows[i][uid].get("position")
        return valid_point(pos) and surface.distance_at(pos) > 1

    for outside, indices in groupby(range(len(rows)), remote):
        if not outside:
            continue
        span = list(indices)
        a, b = span[0] - 1, span[-1] + 1
        if a < 0 or b >= len(rows) or not 500 <= times[b] - times[a] <= 12000:
            continue
        x, y = (rows[i][uid].get("position") for i in (a, b))
        if (
            valid_point(x)
            and valid_point(y)
            and dist(x, y) <= 1
            and max(surface.distance_at(x), surface.distance_at(y)) <= 0.55
            and all(dist(rows[i][uid]["position"], x) >= 12 for i in span)
        ):
            yield a, b, x


def _vote(d, uid):
    scores = d.get("visual_identity_scores", {})
    score = scores.get(uid, 0)
    if not 0 < score <= 1 or any(
        not 0 <= other < score for u, other in scores.items() if u != uid
    ):
        return 0
    return score


def _eligible(d, evidence, t, uid):
    return (
        d.get("visual_team_uid") == evidence.teams[uid]
        and 0.5 <= d.get("detector_score", 0) <= 1
        and valid_point(d.get("center_plot"))
        and evidence.allows(t, d["detection_id"], uid)
    )


def _witness(rows, times, ticks, evidence, uid, center, anchor, step):
    # A stationary label may be propagated for a few seconds before the jump.
    # Require the same label on distinct detector ticks on both sides.
    seen = 0
    for i in range(anchor, len(rows) if step > 0 else -1, step):
        t = times[i]
        p = rows[i][uid]
        if (
            abs(t - times[anchor]) > 5000
            or not valid_point(p.get("position"))
            or dist(center, p["position"]) > 1.5
        ):
            break
        if p.get("identity_status") != "assigned" or t not in ticks:
            continue
        if any(
            d["detection_id"] in p.get("observation_ids", ())
            and not any(
                d["detection_id"] in other.get("observation_ids", ())
                for u, other in rows[i].items()
                if u != uid
            )
            and _eligible(d, evidence, t, uid)
            and dist(p["position"], d["center_plot"]) <= 1
            and _vote(d, uid) >= 0.6
            for d in ticks[t]["detections"]
        ):
            seen += 1
            if seen == 2:
                return i


def _stationary(rows, times, ticks, evidence, surface, uid, a, b, center):
    support = []
    competing = 0
    for i in range(a + 1, b):
        t = times[i]
        if t not in ticks:
            continue
        claimed = {
            oid for p in rows[i].values() for oid in p.get("observation_ids", ())
        }
        nearby = []
        for d in ticks[t]["detections"]:
            if not _eligible(d, evidence, t, uid):
                if (
                    valid_point(d.get("center_plot"))
                    and dist(d["center_plot"], center) <= 1
                ):
                    return
                continue
            xy = d["center_plot"]
            if surface.distance_at(xy) > 0.55:
                continue
            score = _vote(d, uid)
            if dist(center, xy) <= 1:
                if d["detection_id"] in claimed or not score:
                    return
                nearby.append((t, xy, score))
            elif score >= 0.5:
                # A lone distant vote can be noise. Repeated rivals veto the path.
                competing += 1
        if len(nearby) > 1 or competing > 1:
            return
        support.extend(nearby)
    if (
        len(support) < 6
        or sum(score >= 0.1 for _, _, score in support) < 3
        or max(
            y - x
            for x, y in pairwise([times[a], *(t for t, _, _ in support), times[b]])
        )
        > 200
    ):
        return
    point = [median(axis) for axis in zip(*(xy for _, xy, _ in support))]
    if surface.distance_at(point) <= 0.55:
        return point


def proposals(raw, route, source):
    """Use the artwork as a veto and detections as the source of the estimate."""
    frames = route["frames"]
    if (
        not frames
        or raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, ts = _grid(raw, route, source)
    surface = load(source, frames)
    if surface is None:
        return []
    evidence = None
    ticks = dict(zip(ts, observations))
    result = []
    for uid, person in roster.items():
        if not person.get("team_uid"):
            continue
        for a, b, center in _excursions(rows, times, uid, surface):
            if evidence is None:
                evidence = portrait_evidence(raw)
            left, right = (
                _witness(rows, times, ticks, evidence, uid, center, i, step)
                for i, step in ((a, -1), (b, 1))
            )
            if (
                left is None
                or right is None
                or uid in relocated_players(raw, times[left], times[right])
                or not _continuous(frames, rows, [uid], left, right)
                or any(
                    not valid_minimap_frame(frames[i]) or protected_player(rows[i][uid])
                    for i in range(left, right + 1)
                )
                or evidence.blocked(times[left], times[right])
                or not native_window(
                    raw,
                    rows,
                    [uid],
                    left,
                    right,
                    target=uid,
                    output=(times[a + 1], times[b - 1]),
                )
            ):
                continue
            xy = _stationary(rows, times, ticks, evidence, surface, uid, a, b, center)
            if xy is None:
                continue
            points = [dict(video_ms=t, position=list(xy)) for t in times[a + 1 : b]]
            if _limit_motion(
                points, (times[a], center), (times[b], rows[b][uid]["position"])
            ) and all(surface.distance_at(p["position"]) <= 0.55 for p in points):
                result.append(
                    dict(
                        player_uid=uid,
                        reason="stationary_portrait_background_jump",
                        start_ms=times[a],
                        end_ms=times[b],
                        points=points,
                    )
                )
    return result
