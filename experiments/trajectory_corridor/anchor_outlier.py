"""Review isolated remote detections between confirmed crowd contacts.

A long interpolation and a frozen prior can amplify one misplaced detection.
Follow team-coloured centres only for spatial context, leaving the original
assignments and visual observations intact.
"""

from collections import defaultdict
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .long_interpolation import _best_path, _candidate_centres, _smooth
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _SPEED
from .portal_return import _owned
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _frozen(rows, u, a, b):
    return all(
        p.get("method") == "v2_last_or_next_location"
        and p.get("position_source") == "prior_only"
        and p.get("position") == rows[a][u]["position"]
        for p in (row[u] for row in rows[a + 1 : b])
    )


def _reacquired(p):
    return (
        p.get("break_before")
        and p.get("boundary_reason") == "unsupported_prior_reacquisition"
    )


def _windows(rows, times, u):
    seen = [i for i, row in enumerate(rows) if _observed(row[u])]
    for a, m, b in zip(seen, seen[1:], seen[2:]):
        if (
            m - a < 3
            or not 2000 <= times[m - 1] - times[a + 1] <= 10000
            or not 500 <= times[b] - times[m] <= 3500
        ):
            continue
        left, far, right = (rows[i][u] for i in (a, m, b))
        icon = far["position"]
        if (
            far.get("position_source") != "observed"
            or far.get("identity_status") != "assigned"
            or left.get("break_before")
            or left.get("boundary_reason")
            or not _reacquired(right)
            or dist(left["position"], right["position"]) > 15
            or dist(left["position"], icon) < 20
            or dist(icon, right["position"])
            <= max(20, 3 + _SPEED * (times[b] - times[m]))
        ):
            continue
        if all(
            p.get("method") == "v2_bracket"
            and p.get("position_source") == "interpolated"
            and valid_point(p.get("position"))
            for p in (row[u] for row in rows[a + 1 : m])
        ) and _frozen(rows, u, m, b):
            yield a, m, m, b

    # A burst of two weak readings may open its own track between frozen
    # priors. Require independent, impossible jumps at both track boundaries.
    for a, m, n, b in zip(seen, seen[1:], seen[2:], seen[3:]):
        if (
            m - a < 3
            or not 1000 <= times[m - 1] - times[a + 1] <= 5000
            or times[n] - times[m] > 500
            or times[b] - times[n] < 1000
            or times[b] - times[m] > 5000
        ):
            continue
        left, first, last, right = (rows[i][u] for i in (a, m, n, b))
        if (
            left.get("break_before")
            or left.get("boundary_reason")
            or not _reacquired(first)
            or not _reacquired(right)
            or dist(left["position"], right["position"]) > 15
            or dist(first["position"], last["position"]) > 1
            or dist(left["position"], first["position"])
            <= max(20, 3 + _SPEED * (times[m] - times[a]))
            or dist(last["position"], right["position"])
            <= max(20, 3 + _SPEED * (times[b] - times[n]))
            or not _frozen(rows, u, a, m)
            or not _frozen(rows, u, n, b)
        ):
            continue
        yield a, m, n, b


def _witness(rows, times, u, start, step, ev):
    # The exact edge of a stack is often blended. Confirm it with two
    # independent identity readings along the same local track.
    origin = rows[start][u]["position"]
    count = 0
    for i in range(start, len(rows) if step > 0 else -1, step):
        p = rows[i][u]
        if (
            abs(times[start] - times[i]) > 1200
            or not valid_point(p.get("position"))
            or dist(origin, p["position"]) > 4
        ):
            return
        if i != start and (p.get("break_before") or p.get("boundary_reason")):
            return
        if not _observed(p):
            continue
        d = _owned(rows[i], times[i], u, ev)
        if not d or d["detector_score"] < 0.5:
            return
        if _identity_vote(d, u) >= 0.6:
            count += 1
            if count == 2:
                return i


def _isolated(raw, rows, times, u, a, m, n, b, ev, surface):
    if m != n:
        anchors = {oid for j in (m, n) for oid in rows[j][u]["observation_ids"]}
        if (
            any(surface.distance_at(rows[j][u]["position"]) > 0.55 for j in (a, b))
            or any(surface.distance_at(rows[j][u]["position"]) < 5 for j in (m, n))
            or any(
                oid not in anchors
                for row in rows[m : n + 1]
                for key in ("identity_support_ids", "support_ids")
                for oid in row[u].get(key, ())
            )
        ):
            return False
    for i in range(a + 1, b):
        p = rows[i][u]
        if not (i == m < n) and (p.get("boundary_reason") or p.get("break_before")):
            return False
        native = next(q for q in raw["frames"][i]["players"] if q["player_uid"] == u)
        if i in (m, n):
            d = _owned(rows[i], times[i], u, ev)
            if (
                not d
                or d["detector_score"] > 0.6
                or _identity_vote(d, u) < 0.6
                or (m != n and surface.distance_at(d["center_plot"]) < 5)
                or p.get("position_source") != "observed"
                or p.get("identity_status") != "assigned"
                or native.get("position_source") != "observed"
                or native.get("identity_status") != "assigned"
                or native.get("position") != p["position"]
                or native.get("observation_ids") != p["observation_ids"]
                or any(
                    d["detection_id"] in q.get("observation_ids", ())
                    for q in raw["frames"][i]["players"]
                    if q["player_uid"] != u
                )
            ):
                return False
        elif (
            p.get("observation_ids")
            or native.get("position") is not None
            or native.get("observation_ids")
            or native.get("identity_status") == "assigned"
        ):
            return False
        elif m < i < n:
            if (
                p.get("method") != "v2_bracket"
                or p.get("position_source") != "interpolated"
                or not valid_point(p.get("position"))
                or dist(p["position"], rows[m][u]["position"]) > 1
            ):
                return False
        elif p.get("identity_status") == "assigned":
            return False
    return True


def _track(ticks, grid, by_time, ev, u, surface, icon, start, end, left, right, burst):
    # A second credible remote reading or an independent identity anchor
    # could indicate a real displacement. Do not replace either.
    valid = []
    for tick in ticks:
        t = tick["video_ms"]
        if not start < t < end:
            continue
        selected = []
        for d in tick["detections"]:
            if not ev.allows(t, d["detection_id"], u):
                continue
            pos = d.get("center_plot")
            if not valid_point(pos):
                return
            # A burst can include unassigned detector duplicates. Only
            # discount weak duplicates at the same deep off-map location.
            if (
                burst is not None
                and abs(t - burst) <= 500
                and dist(pos, icon["center_plot"]) <= 3
                and surface.distance_at(pos) >= 5
                and 0 < d.get("detector_score", 0) <= 0.6
            ):
                continue
            if (
                _identity_vote(d, u) >= 0.4
                and d["detection_id"] != icon["detection_id"]
            ):
                return
            if (
                dist(pos, icon["center_plot"]) <= 3
                and d.get("detector_score", 0) >= 0.4
                and d["detection_id"] != icon["detection_id"]
            ):
                return
            selected.append(d)
        valid.append(dict(tick, detections=selected))
    candidates = list(
        _candidate_centres(
            valid,
            grid,
            ev.teams,
            u,
            surface,
            icon["center_plot"],
            start,
            end,
            left,
            right,
            set(),
        )
    )
    path = _best_path(candidates, surface, start, end, left, right)
    if len(path) < (end - start) / 120 or any(
        v[0] - p[0] > 500 for p, v in pairwise(path)
    ):
        return
    # A single optimal chain may jump between teammates during a merge.
    # Average the local group instead of adopting its leader's identity.
    nearby = defaultdict(list)
    for t, pos, _ in candidates:
        nearby[t].append(pos)
    knots = []
    clustered = 0
    supported = 0
    for t, xy, score in path:
        group = [p for p in nearby[t] if dist(p, xy) <= 6]
        # Multiple overlapping detector boxes can describe just one
        # portrait. Require independent ownership nearby on most ticks.
        row = by_time[t]
        for q, p in row.items():
            if (
                q == u
                or ev.teams[q] != ev.teams[u]
                or not _observed(p)
                or dist(p["position"], xy) > 6
            ):
                continue
            d = _owned(row, t, q, ev)
            if d and _identity_vote(d, q) >= 0.6:
                supported += 1
                break
        if len(group) >= 2:
            clustered += 1
        knots.append((t, [sum(axis) / len(axis) for axis in zip(*group)], score))
    if clustered >= len(path) * 0.75 and supported >= len(path) * 0.6:
        return knots


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    fs = route["frames"]
    ev = None
    result = []
    for u, person in roster.items():
        if not person.get("team_uid"):
            continue
        for a, m, n, b in _windows(rows, times, u):
            if ev is None:
                ev = portrait_evidence(raw)
                surface = load(source, fs)
                if surface is None:
                    return []
                grid = dict(zip(times, fs))
                by_time = dict(zip(times, rows))
            lo = _witness(rows, times, u, a, -1, ev)
            hi = _witness(rows, times, u, b, 1, ev)
            if lo is None or hi is None:
                continue
            actors = {q for q, team in ev.teams.items() if team == ev.teams[u]}
            if (
                not _continuous(fs, rows, actors, lo, hi)
                or relocated_players(raw, times[lo], times[hi]) & actors
                or any(
                    not valid_minimap_frame(fs[i])
                    or not valid_minimap_frame(raw["frames"][i])
                    or any(
                        protected_player(rows[i][q])
                        or rows[i][q].get("method") == "native_teleport_occluded"
                        for q in actors
                    )
                    or any(
                        p.get("method") == "native_teleport_occluded"
                        for p in raw["frames"][i]["players"]
                        if p["player_uid"] in actors
                    )
                    for i in range(lo, hi + 1)
                )
                or not native_window(
                    raw,
                    rows,
                    actors,
                    lo,
                    hi,
                    target=u,
                    output=(times[a + 1], times[b - 1]),
                )
                or not _isolated(raw, rows, times, u, a, m, n, b, ev, surface)
            ):
                continue
            start, end = times[a], times[b]
            left, right = rows[a][u]["position"], rows[b][u]["position"]
            icon = ev.detection(times[m], rows[m][u]["observation_ids"][0])
            knots = _track(
                ticks,
                grid,
                by_time,
                ev,
                u,
                surface,
                icon,
                start,
                end,
                left,
                right,
                times[m] if m != n else None,
            )
            if not knots:
                continue
            repaired = _smooth(
                times[a : b + 1], [(start, left, 0), *knots, (end, right, 0)], surface
            )
            if repaired:
                path, edges = repaired
                result.append(
                    dict(
                        player_uid=u,
                        start_ms=start,
                        end_ms=end,
                        reason="isolated_remote_anchor",
                        measured_ticks=len(knots),
                        repaired_edges=edges,
                        points=[
                            dict(video_ms=t, position=p)
                            for t, p in zip(times[a + 1 : b], path[1:-1])
                        ],
                    )
                )
    return result
