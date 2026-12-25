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
            yield a, m, m, b, False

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
        yield a, m, n, b, False

    # Two expired priors can isolate a singleton followed by a brief burst
    # on a different part of the background. The jump must be impossible
    # even with both priors' missing time available for travel.
    for j in range(1, len(seen) - 4):
        a, m, first = seen[j - 1 : j + 2]
        if times[first] - times[m] < 5000 or times[m] - times[a] < 1000:
            continue
        k = j + 2
        while k < len(seen) and times[seen[k]] - times[first] <= 1200:
            k += 1
        if k == len(seen) or k - j < 4:
            continue
        n, b = seen[k - 1 : k + 1]
        if (
            times[b] - times[n] < 5000
            or times[b] - times[a] > 20000
            or not _reacquired(rows[first][u])
            or not _reacquired(rows[b][u])
            or rows[first - 1][u].get("method") != "expired_observer_prior"
            or rows[b - 1][u].get("method") != "expired_observer_prior"
            or dist(rows[m][u]["position"], rows[first][u]["position"])
            <= 5 + _SPEED * (times[first] - times[m])
            or dist(rows[m][u]["position"], rows[a][u]["position"]) < 15
            or dist(rows[n][u]["position"], rows[b][u]["position"]) < 20
            or any(
                dist(rows[i][u]["position"], rows[first][u]["position"]) > 5
                for i in seen[j + 1 : k]
            )
        ):
            continue
        yield a, m, n, b, True


def _background(raw, rows, times, u, a, m, n, b, ev, surface):
    # A lone exit portrait is admissible only when the native capture
    # also assigned it with a strong detector and identity vote.
    exit_det = _owned(rows[b], times[b], u, ev)
    if (
        not exit_det
        or exit_det["detector_score"] < 0.7
        or _identity_vote(exit_det, u) < 0.9
        or rows[a][u].get("break_before")
        or rows[a][u].get("boundary_reason")
        or rows[m][u].get("identity_status") != "assigned"
        or surface.distance_at(rows[a][u]["position"]) > 0.55
    ):
        return False
    for i in range(a + 1, b + 1):
        p = rows[i][u]
        native = next(q for q in raw["frames"][i]["players"] if q["player_uid"] == u)
        if (p.get("boundary_reason") or p.get("break_before")) and not _reacquired(p):
            if p.get("boundary_reason") or (
                p.get("method") != "expired_observer_prior"
                and valid_minimap_frame(raw["frames"][i - 1])
            ):
                return False
        if _observed(p) and any(
            p["observation_ids"][0] in q.get("observation_ids", ())
            for q in raw["frames"][i]["players"]
            if q["player_uid"] != u
        ):
            return False
        if (
            native.get("position") is not None
            or native.get("observation_ids")
            or native.get("identity_status") == "assigned"
            or i in (m, b)
        ):
            if (
                not _observed(p)
                or p.get("position_source") != "observed"
                or native.get("position_source") != "observed"
                or native.get("identity_status") != "assigned"
                or native.get("position") != p["position"]
                or native.get("observation_ids") != p["observation_ids"]
            ):
                return False
        if i == b:
            return (
                p.get("identity_status") == "assigned"
                and surface.distance_at(p["position"]) <= 0.55
            )
        if _observed(p):
            d = _owned(rows[i], times[i], u, ev)
            margin = 1 if i == m else 3
            if (
                not d
                or d["detector_score"] > 0.7
                or surface.distance_at(d["center_plot"]) < margin
                or surface.distance_at(p["position"]) < margin
                or (i != m and p.get("identity_status") != "ambiguous")
            ):
                return False
        elif p.get("observation_ids") or p.get("identity_status") == "assigned":
            return False
        elif valid_minimap_frame(raw["frames"][i]) and p.get("method") not in (
            "expired_observer_prior",
            "v2_last_or_next_location",
            "v2_bracket",
        ):
            return False


def _supported_gap(rows, times, actors, u, ev, a, b, i, point):
    # Registration can drop out for one timestamp. Require the same
    # independently assigned teammate in the local stack on both sides.
    sides = []
    for step in (-1, 1):
        seen = set()
        j = i + step
        while a <= j <= b and abs(times[j] - times[i]) <= 250:
            for q in actors - {u}:
                d = _owned(rows[j], times[j], q, ev)
                if (
                    d
                    and rows[j][q].get("identity_status") == "assigned"
                    and dist(d["center_plot"], point) <= 3
                ):
                    seen.add(q)
            j += step
        sides.append(seen)
    return bool(sides[0] & sides[1])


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


def _track(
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
    burst,
    background,
):
    # A second credible remote reading or an independent identity anchor
    # could indicate a real displacement. Do not replace either.
    valid = []
    for tick in ticks:
        t = tick["video_ms"]
        if not start < t < end:
            continue
        if background and not valid_minimap_frame(grid[t]):
            if tick["detections"] or valid_minimap_frame(tick):
                return
            continue
        selected = []
        for d in tick["detections"]:
            if not ev.allows(t, d["detection_id"], u):
                continue
            pos = d.get("center_plot")
            if not valid_point(pos):
                return
            if background:
                if surface.distance_at(pos) >= 1:
                    continue
                if _identity_vote(d, u) >= 0.7:
                    return
                selected.append(d)
                continue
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
        for a, m, n, b, background in _windows(rows, times, u):
            if ev is None:
                ev = portrait_evidence(raw)
                surface = load(source, fs)
                if surface is None:
                    return []
                grid = dict(zip(times, fs))
                by_time = dict(zip(times, rows))
            lo = _witness(rows, times, u, a, -1, ev)
            hi = b if background else _witness(rows, times, u, b, 1, ev)
            if lo is None or hi is None:
                continue
            actors = {q for q, team in ev.teams.items() if team == ev.teams[u]}
            gaps = {i for i in range(lo, hi + 1) if not valid_minimap_frame(fs[i])}
            check = _background if background else _isolated
            if (
                (gaps and (not background or len(gaps) > 1 or not a < min(gaps) < m))
                or not _continuous(fs, rows, actors, lo, hi)
                or relocated_players(raw, times[lo], times[hi]) & actors
                or any(
                    valid_minimap_frame(fs[i]) != valid_minimap_frame(raw["frames"][i])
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
                or not check(raw, rows, times, u, a, m, n, b, ev, surface)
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
                background,
            )
            if not knots:
                continue
            stamps = [times[i] for i in range(a, b + 1) if i not in gaps]
            repaired = _smooth(
                stamps, [(start, left, 0), *knots, (end, right, 0)], surface
            )
            if repaired:
                path, edges = repaired
                if gaps and not _supported_gap(
                    rows, times, actors, u, ev, a, b, min(gaps), path[min(gaps) - a - 1]
                ):
                    continue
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
                            for t, p in zip(stamps[1:-1], path[1:-1])
                        ],
                    )
                )
    return result
