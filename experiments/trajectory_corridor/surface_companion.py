"""Rejoin a moving portrait when the route jumps to an off-map marker.

A guide supplies spatial support only. Keep its detections and identity intact.
"""

from itertools import groupby
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import nodes, valid_point

from .long_interpolation import _best_path, _smooth
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _spans(rows, times, live, uid, surface):
    outside = [
        i
        for i, row in enumerate(rows)
        if live[i]
        and valid_point(xy := row[uid].get("position"))
        and surface.distance_at(xy) > 1
    ]
    for _, indices in groupby(enumerate(outside), key=lambda item: item[1] - item[0]):
        cells = [i for _, i in indices]
        m, n = cells[0], cells[-1]
        if not 1500 <= times[n] - times[m] <= 12000:
            continue

        def anchor(seq):
            return next(
                (
                    i
                    for i in seq
                    if live[i]
                    and _observed(rows[i][uid])
                    and surface.distance_at(rows[i][uid]["position"]) <= 0.55
                ),
                None,
            )

        a = anchor(range(m - 1, -1, -1))
        b = anchor(range(n + 1, len(times)))
        if a is None or b is None or times[b] - times[a] > 12000:
            continue
        left, right = rows[a][uid]["position"], rows[b][uid]["position"]
        # At least one leg is physically impossible. An isolated excursion
        # just outside the approximate artwork is insufficient.
        if dist(left, right) < 3 or not any(
            dist(rows[i][uid]["position"], xy)
            > max(10, 2 + _SPEED * abs(times[i] - times[j]))
            for i, j, xy in ((m, a, left), (n, b, right))
        ):
            continue
        yield a, b


def _identity_vote(detection, uid):
    scores = detection.get("visual_identity_scores", {})
    score = scores.get(uid, 0)
    if 0 < score <= 1 and all(0 <= v < score for q, v in scores.items() if q != uid):
        return score
    return 0


def _witness(rows, times, evidence, uid, endpoint, direction, *, minimum=0.6):
    pos = rows[endpoint][uid]["position"]
    for i in range(endpoint, len(times) if direction > 0 else -1, direction):
        if abs(times[i] - times[endpoint]) > 1500:
            break
        p = rows[i][uid]
        if not _observed(p) or dist(p["position"], pos) > 5:
            continue
        for oid in p["observation_ids"]:
            t = times[i]
            if not evidence.allows(t, oid, uid) or any(
                oid in other.get("observation_ids", ())
                for key, other in rows[i].items()
                if key != uid
            ):
                continue
            d = evidence.detection(t, oid)
            if (
                d.get("visual_team_uid") == evidence.teams[uid]
                and 0.4 <= d.get("detector_score", 0) <= 1
                and _identity_vote(d, uid) >= minimum
                and valid_point(d.get("center_plot"))
                and dist(p["position"], d["center_plot"]) <= 1
            ):
                return i


def _path(ticks, frames, evidence, uid, surface, start, end, left, right):
    team = evidence.teams[uid]
    candidates = []
    support = {}
    for tick in ticks:
        t = tick["video_ms"]
        if (
            not start < t < end
            or not valid_minimap_frame(tick)
            or not valid_minimap_frame(frames[t])
        ):
            continue
        owners = {}
        for p in frames[t]["players"]:
            for oid in p.get("observation_ids", ()):
                owners.setdefault(oid, set()).add(p["player_uid"])
        for xy, did, _, _ in nodes(tick, frames[t], team, evidence.teams, uid):
            if (
                not evidence.allows(t, did, uid)
                or not valid_point(xy)
                or surface.distance_at(xy) > 0.55
                or dist(left, xy) > 2.5 + _SPEED * (t - start)
                or dist(right, xy) > 2.5 + _SPEED * (end - t)
            ):
                continue
            d = evidence.detection(t, did)
            score = d.get("detector_score", 0)
            if d.get("visual_team_uid") != team or not 0.25 <= score <= 1:
                continue
            current = owners.get(did, set())
            if len(current) > 1:
                continue
            owner = next(iter(current), None)
            if owner is not None and (
                evidence.teams[owner] != team or not evidence.allows(t, did, owner)
            ):
                continue
            # Do not borrow identity votes from a teammate's box.
            strength = _identity_vote(d, uid) if not current else 0
            key = t, tuple(xy)
            if key in support:
                return
            support[key] = (owner, strength)
            candidates.append(
                (t, xy, 0.25 + 0.5 * score + 0.2 * (not current) + 1.5 * strength)
            )
    path = _best_path(candidates, surface, start, end, left, right)
    if len(path) < (end - start) / 120:
        return
    chosen = [support[t, tuple(xy)] for t, xy, _ in path]
    guides = {u for u, _ in chosen if u and u != uid}
    if len(guides) > 1:
        return
    # A long overlap can hide the face. Require a single independently
    # tracked guide and repeated weak votes or explicit unclaimed portraits.
    strong = sum(v >= 0.6 for _, v in chosen)
    if strong < 2 and (
        not guides
        or sum(v >= 0.05 for _, v in chosen) < 2
        or sum(u in guides for u, _ in chosen) < 0.3 * len(path)
    ):
        return
    return path, guides, strong


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    fs = route["frames"]
    surface = load(source, fs)
    if surface is None:
        return []
    live = [valid_minimap_frame(f) for f in fs]
    frames = dict(zip(times, fs))
    evidence = None
    result = []
    for uid, player in roster.items():
        if not player.get("team_uid"):
            continue
        for a, b in _spans(rows, times, live, uid, surface):
            if evidence is None:
                evidence = portrait_evidence(raw)
            # The actual bracket anchors must not be forbidden for the target,
            # even when stronger neighbouring observations confirm identity.
            if not all(
                any(
                    evidence.allows(times[i], oid, uid)
                    for oid in rows[i][uid]["observation_ids"]
                )
                for i in (a, b)
            ):
                continue
            if not all(live[a : b + 1]):
                continue
            start, end = times[a], times[b]
            left, right = rows[a][uid]["position"], rows[b][uid]["position"]
            candidate = _path(
                ticks, frames, evidence, uid, surface, start, end, left, right
            )
            if not candidate:
                continue
            path, guides, strong = candidate
            # With repeated direct votes along the entire unowned path, a
            # lower-confidence first portrait can anchor the start. Never
            # extend the search for a better witness across a shot boundary.
            if not guides and strong >= 5:
                lo = _witness(rows, times, evidence, uid, a, -1, minimum=0.4)
            else:
                lo = _witness(rows, times, evidence, uid, a, -1)
            hi = _witness(rows, times, evidence, uid, b, 1)
            if lo is None or hi is None or not all(live[lo : hi + 1]):
                continue
            actors = guides | {uid}
            if (
                relocated_players(raw, times[lo], times[hi]) & actors
                or not _continuous(fs, rows, actors, lo, hi)
                or not native_window(
                    raw,
                    rows,
                    actors,
                    lo,
                    hi,
                    target=uid,
                    output=(times[a + 1], times[b - 1]),
                )
                or any(
                    protected_player(rows[i][u])
                    for i in range(lo, hi + 1)
                    for u in actors
                )
            ):
                continue
            repaired = _smooth(
                times[a : b + 1], [(start, left, 0), *path, (end, right, 0)], surface
            )
            if not repaired:
                continue
            xy, _ = repaired
            result.append(
                dict(
                    player_uid=uid,
                    start_ms=start,
                    end_ms=end,
                    guide=next(iter(guides), None),
                    reason="off_surface_team_path",
                    measured_ticks=len(path),
                    points=[
                        dict(video_ms=t, position=pos)
                        for t, pos in zip(times[a + 1 : b], xy[1:-1])
                    ],
                )
            )
    return result
