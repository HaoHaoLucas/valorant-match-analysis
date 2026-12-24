"""Recover gaps split by a spurious observation on a fixed background feature."""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import nodes, valid_point

from .long_interpolation import _best_path, _smooth
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _witness
from .weak_observation import _grid


def _gaps(rows, uid):
    def missing(i):
        p = rows[i][uid]
        return (
            p.get("method") == "unsupported_identity_prior"
            and p.get("position") is None
            and not p.get("observation_ids")
        )

    for match, indices in groupby(range(len(rows)), missing):
        if match:
            run = list(indices)
            yield run[0], run[-1]


def _spans(rows, times, uid, surface):
    for (a, m), (n, b) in pairwise(_gaps(rows, uid)):
        if (
            not a
            or b + 1 == len(rows)
            or not (
                2000 <= times[b] - times[a] <= 15000
                and min(times[m] - times[a], times[b] - times[n]) >= 400
                and 300 <= times[n - 1] - times[m + 1] <= 4000
            )
        ):
            continue
        left, right = (rows[i][uid].get("position") for i in (a - 1, b + 1))
        if not all(
            valid_point(x) and surface.distance_at(x) <= 0.55 for x in (left, right)
        ):
            continue
        icon = rows[m + 1][uid].get("position")
        if (
            not valid_point(icon)
            or min(dist(icon, left), dist(icon, right)) < 10
            or dist(left, right) > 10
        ):
            continue
        if all(
            p.get("identity_status") == "ambiguous"
            and p.get("method")
            in ("v2_bracket", "v2_last_or_next_location", "v2_track_assignment")
            and valid_point(p.get("position"))
            and dist(p["position"], icon) <= 0.8
            and surface.distance_at(p["position"]) > 1
            for p in (rows[i][uid] for i in range(m + 1, n))
        ):
            yield a - 1, b + 1, m + 1, n - 1, icon


def _persistent(ticks, rows, times, evidence, uid, a, b, m, n, icon):
    # An invalid location alone could reflect registration error. Require a
    # stationary detector response even when the player is elsewhere, plus
    # repeated contradictory colour evidence at the actual assignments.
    wrong = set()
    opponents = set(evidence.teams.values()) - {None, evidence.teams[uid]}
    for i in range(m, n + 1):
        p = rows[i][uid]
        if p["method"] != "v2_track_assignment":
            if p.get("observation_ids"):
                return False
            continue
        if not _observed(p):
            return False
        for oid in p["observation_ids"]:
            d = evidence.detection(times[i], oid)
            if (
                not d
                or not _ordinary(d)
                or not valid_point(d.get("center_plot"))
                or dist(d["center_plot"], icon) > 0.8
            ):
                return False
            if d.get("visual_team_uid") in opponents:
                wrong.add(times[i])
    if len(wrong) < 3 or max(wrong) - min(wrong) < 250:
        return False
    before, after = [], []
    for tick in ticks:
        t = tick["video_ms"]
        if times[a] <= t <= times[b] or not valid_minimap_frame(tick):
            continue
        if any(
            _ordinary(d)
            and valid_point(d.get("center_plot"))
            and dist(d["center_plot"], icon) <= 0.8
            and evidence.detection(t, d["detection_id"]) is not None
            for d in tick["detections"]
        ):
            (before if t < times[a] else after).append(t)
    return all(len(x) >= 8 and x[-1] - x[0] >= 1000 for x in (before, after))


def _path(ticks, grid, evidence, uid, surface, start, end, left, right, relocated):
    team = evidence.teams[uid]
    candidates = []
    owners = {}
    for tick in ticks:
        t = tick["video_ms"]
        if not start < t < end:
            continue
        frame = grid[t]
        for xy, did, _, _ in nodes(tick, frame, team, evidence.teams, uid):
            if (
                not evidence.allows(t, did, uid)
                or not valid_point(xy)
                or surface.distance_at(xy) > 0.55
            ):
                continue
            d = evidence.detection(t, did)
            score = d.get("detector_score", 0)
            if d.get("visual_team_uid") != team or not 0.3 <= score <= 1:
                continue
            if any(
                dist(xy, q) > min(10, 2.5 + _SPEED * dt)
                for q, dt in ((left, t - start), (right, end - t))
            ):
                continue
            # A merged portrait can support location only. Never transfer its
            # identity or let its owner's confidence bias the hidden player.
            owners_here = [
                p for p in frame["players"] if did in p.get("observation_ids", ())
            ]
            if any(
                not valid_point(p.get("position"))
                or dist(p["position"], xy) > 1
                or p.get("identity_conflict")
                for p in owners_here
            ):
                continue
            guides = {p["player_uid"] for p in owners_here}
            if guides & relocated or any(
                evidence.teams[g] != team or not evidence.allows(t, did, g)
                for g in guides
            ):
                continue
            key = t, tuple(xy)
            if key in owners:
                return
            owners[key] = guides
            candidates.append((t, xy, 0.5 + 0.5 * score))
    path = _best_path(candidates, surface, start, end, left, right)
    if len(path) < (end - start) / 120 or any(
        y[0] - x[0] > 450 for x, y in pairwise(path)
    ):
        return
    support = [owners[t, tuple(xy)] for t, xy, _ in path]
    if sum(not g for g in support) < 0.15 * len(path) or sum(
        len(g) >= 2 for g in support
    ) < 0.1 * len(path):
        return
    return path, set().union(*support)


def proposals(raw, route, source):
    frames = route["frames"]
    if (
        not frames
        or raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    surface = load(source, frames)
    if surface is None:
        return []
    grid = dict(zip(times, frames))
    evidence = None
    result = []
    for uid, person in roster.items():
        if not person.get("team_uid"):
            continue
        for a, b, m, n, icon in _spans(rows, times, uid, surface):
            if evidence is None:
                evidence = portrait_evidence(raw)
            lo = _witness(rows, times, evidence, uid, a, -1)
            hi = _witness(rows, times, evidence, uid, b, 1)
            if (
                lo is None
                or hi is None
                or evidence.blocked(times[lo], times[hi])
                or not all(valid_minimap_frame(f) for f in frames[lo : hi + 1])
            ):
                continue
            # The witnesses may be stronger than the endpoints. Do not use
            # them to override a conflicting or ineligible endpoint.
            if any(
                rows[i][uid].get("identity_conflict")
                or any(
                    not evidence.allows(times[i], oid, uid)
                    for oid in rows[i][uid].get("observation_ids", ())
                )
                for i in (a, b)
            ):
                continue
            if not _persistent(ticks, rows, times, evidence, uid, a, b, m, n, icon):
                continue
            start, end = times[a], times[b]
            left, right = rows[a][uid]["position"], rows[b][uid]["position"]
            relocated = relocated_players(raw, times[lo], times[hi])
            candidate = _path(
                ticks, grid, evidence, uid, surface, start, end, left, right, relocated
            )
            if not candidate:
                continue
            path, guides = candidate
            actors = guides | {uid}
            if (
                relocated & actors
                or not _continuous(frames, rows, actors, lo, hi)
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
                    protected_player(rows[i][p])
                    for i in range(lo, hi + 1)
                    for p in actors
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
                    reason="stationary_marker_between_gaps",
                    measured_ticks=len(path),
                    points=[
                        dict(video_ms=t, position=q)
                        for t, q in zip(times[a + 1 : b], xy[1:-1])
                    ],
                )
            )
    return result
