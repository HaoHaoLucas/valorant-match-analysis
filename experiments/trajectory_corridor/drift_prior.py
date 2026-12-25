"""Review prior positions inherited from an unreachable portrait.

Two independent failure modes can leave a player attached to a distant
marker. An isolated weak track can contaminate an opening, or the same
background feature can attract detections even while the player is clearly
visible elsewhere. Only propose a path alongside a uniquely supported ally.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point

from .fast_contact import _owned
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _repair, _SPEED
from .portal_return import _owned as _exclusive
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _fill, _grid


def _windows(rows, times, uid):
    """Find an unreachable reacquisition after a stale last position."""
    seen = [i for i, row in enumerate(rows) if _observed(row[uid])]
    for j, (last, b) in enumerate(pairwise(seen)):
        right = rows[b][uid]
        marker = rows[last][uid]["position"]
        elapsed = times[b] - times[last]
        if (
            not 500 <= elapsed <= 3000
            or not right.get("break_before")
            or right.get("boundary_reason") != "unsupported_prior_reacquisition"
            or dist(right["position"], marker) <= max(12, 3 + _SPEED * elapsed)
            or rows[last + 1][uid].get("method") != "v2_last_or_next_location"
        ):
            continue
        if j == 0:
            if (
                1500 <= times[b] - times[0] <= 4000
                and last > 1
                and rows[last][uid].get("identity_status") == "ambiguous"
                and rows[last][uid].get("position_source") == "tracked"
                and rows[0][uid].get("method") == "unsupported_identity_prior"
                and rows[b - 1][uid].get("method") == "unsupported_identity_prior"
            ):
                yield None, last, last, b
            continue
        start = j
        while start > 0 and dist(rows[seen[start - 1]][uid]["position"], marker) <= 0.8:
            start -= 1
        if not start or j - start < 2:
            continue
        a, first = seen[start - 1], seen[start]
        left = rows[a][uid]["position"]
        if (
            times[b] - times[a] <= 6500
            and times[last] - times[first] >= 300
            and rows[first][uid].get("boundary_reason")
            == "unsupported_prior_reacquisition"
            and rows[first][uid].get("break_before")
            and dist(left, marker) > max(12, 3 + _SPEED * (times[first] - times[a]))
            and dist(left, right["position"]) <= _SPEED * (times[b] - times[a])
        ):
            yield a, first, last, b


def _background(ticks, times, marker, a, b, ev, uid):
    """Require long-lived detections on both sides and conflicting colors."""
    before, after, wrong = set(), set(), set()
    opponents = set(ev.teams.values()) - {None, ev.teams[uid]}
    for tick in ticks:
        t = tick["video_ms"]
        if times[a] <= t <= times[b] or not valid_minimap_frame(tick):
            continue
        for d in tick["detections"]:
            if (
                not _ordinary(d)
                or not valid_point(d.get("center_plot"))
                or dist(d["center_plot"], marker) > 0.8
                or ev.detection(t, d["detection_id"]) is None
            ):
                continue
            (before if t < times[a] else after).add(t)
            if d.get("visual_team_uid") in opponents:
                wrong.add(t)
    return all(
        len(stamps) >= 6 and max(stamps) - min(stamps) >= 1000
        for stamps in (before, after, wrong)
    )


def _return(rows, times, uid, b, ev):
    """Two separate exclusive readings must confirm the reacquisition."""
    point = rows[b][uid]
    if not all(ev.allows(times[b], oid, uid) for oid in point["observation_ids"]):
        return
    seen = 0
    for i in range(b, len(rows)):
        p = rows[i][uid]
        if (
            times[i] - times[b] > 500
            or not valid_point(p.get("position"))
            or dist(p["position"], point["position"]) > 3
            or i > b
            and (p.get("break_before") or p.get("boundary_reason"))
        ):
            return
        if _owned(ev, rows[i], times[i], uid, 0.6):
            seen += 1
            if seen == 2:
                return i


def _interior(rows, times, uid, a, first, last, b, ev):
    marker = rows[last][uid]["position"]
    lo = 0 if a is None else a + 1
    for i in range(lo, b):
        p = rows[i][uid]
        method = p.get("method")
        if (p.get("boundary_reason") and (a is None or i != first)) or (
            i != first
            and i > lo
            and p.get("break_before")
            and p.get("position") is not None
            and rows[i - 1][uid].get("position") is not None
        ):
            return False
        if _observed(p):
            d = _exclusive(rows[i], times[i], uid, ev)
            if not d or not _ordinary(d) or dist(p["position"], marker) > 0.8:
                return False
            if a is None and not 0 < _identity_vote(d, uid) < 0.5:
                return False
        elif p.get("observation_ids"):
            return False
        elif method == "v2_bracket" and first < i < last:
            if (
                p.get("position_source") != "interpolated"
                or not valid_point(p.get("position"))
                or dist(p["position"], marker) > 0.8
            ):
                return False
        elif method == "v2_last_or_next_location":
            expected = (
                rows[a][uid]["position"] if a is not None and i < first else marker
            )
            if (
                p.get("identity_status") == "assigned"
                or p.get("position_source") != "prior_only"
                or p.get("position") != expected
            ):
                return False
        elif (
            a is not None
            or method != "unsupported_identity_prior"
            or p.get("identity_status") != "unassigned"
            or p.get("position") is not None
        ):
            return False
    return True


def _guide(rows, times, uid, v, start, b, ev, opening):
    path = [row[v].get("position") for row in rows[start : b + 1]]
    if (
        not all(valid_point(p) for p in path)
        or dist(path[-1], rows[b][uid]["position"]) > 3
        or not opening
        and dist(path[0], rows[start][uid]["position"]) > 3
        or any(dist(x, y) > 1 for x, y in pairwise(path))
        or any(
            row[v].get("break_before") or row[v].get("boundary_reason")
            for row in rows[start + 1 : b + 1]
        )
    ):
        return False
    seen = [i for i in range(start, b + 1) if _owned(ev, rows[i], times[i], v)]
    return len(seen) >= max(6, len(path) * 0.2) and all(
        times[j] - times[i] <= 500 for i, j in pairwise([start, *seen, b])
    )


def _path(surface, rows, times, uid, guide, a, b, free):
    start = 0 if a is None else a
    path = []
    for i in range(start, b + 1):
        pos = rows[i][guide]["position"]
        for end in (b,) if a is None else (a, b):
            w = 1 - abs(times[end] - times[i]) / 750
            if w > 0:
                pos = [
                    x + w * (y - z)
                    for x, y, z in zip(
                        pos, rows[end][uid]["position"], rows[end][guide]["position"]
                    )
                ]
        path.append(pos)
    # Opening stacks lack a left identity anchor. Follow the contiguous
    # run of unclaimed team boxes while it is separable from the guide.
    if free:
        first, last = free[0][0], free[-1][0]
        lo = max(0, bisect_left(times, times[first] - 750) - 1)
        hi = min(b, bisect_left(times, times[last] + 750))
        knots = list(free)
        if lo < first:
            knots.insert(0, (lo, rows[lo][guide]["position"], 0))
        if hi < b:
            knots.append((hi, rows[hi][guide]["position"], 0))
        knots.append((b, rows[b][uid]["position"], 0))
        leg = _fill(knots, times)
        path[lo:] = [leg[i] for i in range(lo, b + 1)]
    path[-1] = rows[b][uid]["position"]
    if a is not None:
        path[0] = rows[a][uid]["position"]
    if not all(map(valid_point, path)):
        return
    repaired = _repair(surface, times[start : b + 1], path)
    if (
        repaired
        and all(dist(x, repaired[0][i - start]) <= 1 for i, x, _ in free)
        and all(
            dist(x, rows[i][guide]["position"]) <= 3.5
            for i, x in enumerate(repaired[0], start)
        )
    ):
        return dict(enumerate(repaired[0], start))


def _opening_support(raw, rows, times, ticks, uid, guide, first, ev):
    free = []
    distinct = 0
    others = [v for v, team in ev.teams.items() if v != uid and team == ev.teams[uid]]
    for i in range(first):
        for d in ticks.get(times[i], ()):
            if (
                d.get("visual_team_uid") != ev.teams[uid]
                or not 0.4 <= d.get("detector_score", 0) <= 1
                or not _ordinary(d)
                or not ev.allows(times[i], d["detection_id"], uid)
                or not valid_point(d.get("center_plot"))
                or dist(d["center_plot"], rows[i][guide]["position"]) > 3.5
                or any(
                    d["detection_id"] in p.get("observation_ids", ())
                    for p in (*raw["frames"][i]["players"], *rows[i].values())
                )
            ):
                continue
            if free:
                prev, xy, _ = free[-1]
                if (
                    not 0 < times[i] - times[prev] <= 150
                    or dist(d["center_plot"], xy) > 1
                ):
                    return
            if all(
                _owned(ev, rows[i], times[i], v)
                and dist(rows[i][v]["position"], d["center_plot"]) >= 0.5
                for v in others
            ):
                distinct += 1
            free.append((i, d["center_plot"], _identity_vote(d, uid)))
    if (
        len(free) >= 5
        and distinct >= 3
        and times[free[-1][0]] - times[free[0][0]] >= 300
        and max(v for _, _, v in free) > 0
    ):
        return free


def _support(raw, rows, times, ticks, uid, a, first, last, b, ev, path):
    marker = rows[last][uid]["position"]
    direct = set()
    for i in range(0 if a is None else a + 1, b):
        players = raw["frames"][i]["players"]
        p = next(q for q in players if q["player_uid"] == uid)
        ids = p.get("observation_ids", ())
        if (
            p.get("position") is not None
            or ids
            or p.get("identity_status") == "assigned"
        ):
            if a is None or len(ids) != 1 or not ev.allows(times[i], ids[0], uid):
                return False
            d = ev.detection(times[i], ids[0])
            if (
                not _ordinary(d)
                or p.get("identity_status") != "assigned"
                or p.get("position_source") != "observed"
                or d.get("visual_team_uid") != ev.teams[uid]
                or not 0.25 <= d.get("detector_score", 0) <= 1
                or not valid_point(d.get("center_plot"))
                or d["center_plot"] != p.get("position")
                or any(
                    ids[0] in q.get("observation_ids", ())
                    for q in (*players, *rows[i].values())
                    if q["player_uid"] != uid
                )
            ):
                return False
            if dist(p["position"], marker) > 0.8:
                if dist(p["position"], path[i]) > 2 or _identity_vote(d, uid) < 0.6:
                    return False
                direct.add(i)
        for d in ticks.get(times[i], ()):
            if not ev.allows(times[i], d["detection_id"], uid):
                continue
            xy = d.get("center_plot")
            if not valid_point(xy):
                return False
            if dist(xy, marker) <= 0.8:
                if not _ordinary(d) or a is None and i != first:
                    return False
                continue
            if _identity_vote(d, uid) >= 0.5 and dist(xy, path[i]) > 3.5:
                return False
    if a is None:
        return True
    return any(i < first for i in direct) and any(i > last for i in direct)


def _barrier(raw, fs, rows, actors, i, ev):
    if not valid_minimap_frame(fs[i]) or not valid_minimap_frame(raw["frames"][i]):
        return True
    native = raw["frames"][i]["players"]
    t = fs[i]["video_ms"]
    for p in (*native, *rows[i].values()):
        q = p["player_uid"]
        if q not in actors:
            continue
        if (
            protected_player(p)
            or p.get("method") == "native_teleport_occluded"
            or p.get("identity_conflict")
            or p.get("position_region")
            or p.get("rejected_observation_ids")
            or p.get("camera_gap_estimate")
        ):
            return True
        # A suppressed guide reading is a veto even when nearby frames
        # have enough clean sightings to establish a continuous track.
        for oid in p.get("observation_ids", ()):
            d = ev.detection(t, oid)
            if (
                not ev.allows(t, oid, q)
                or d.get("visual_team_uid") != ev.teams[q]
                or not valid_point(p.get("position"))
                or not valid_point(d.get("center_plot"))
                or dist(p["position"], d["center_plot"]) > 1
                or any(
                    oid in other.get("observation_ids", ())
                    for other in native
                    if other["player_uid"] != q
                )
            ):
                return True
            # The first return may still share the guide's box. Both
            # route entries must explicitly describe this overlap.
            if any(
                oid in other.get("observation_ids", ())
                and (
                    v not in actors
                    or p.get("position_source") != "group_shared"
                    or other.get("position_source") != "group_shared"
                )
                for v, other in rows[i].items()
                if v != q
            ):
                return True
    return False


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    fs = route["frames"]
    ev = None
    out = []
    for uid, person in roster.items():
        team = person.get("team_uid")
        agent = person.get("agent")
        if (
            not team
            or not agent
            or any(
                q != uid
                and r.get("team_uid") == team
                and (r.get("agent") or "").casefold() == agent.casefold()
                for q, r in roster.items()
            )
        ):
            continue
        for a, first, last, b in _windows(rows, times, uid):
            if ev is None:
                ev = portrait_evidence(raw)
                surface = load(source, fs)
                if surface is None:
                    return []
                ticks = {t["video_ms"]: t["detections"] for t in obs}
            start = 0 if a is None else a
            c = _return(rows, times, uid, b, ev)
            if c is None or not _interior(rows, times, uid, a, first, last, b, ev):
                continue
            if a is not None:
                left = _exclusive(rows[a], times[a], uid, ev)
                if (
                    not left
                    or _identity_vote(left, uid) < 0.7
                    or not _background(
                        obs, times, rows[last][uid]["position"], a, b, ev, uid
                    )
                ):
                    continue
            guides = [
                v
                for v, t in ev.teams.items()
                if v != uid
                and t == ev.teams[uid]
                and _guide(rows, times, uid, v, start, b, ev, a is None)
            ]
            if len(guides) != 1:
                continue
            guide = guides[0]
            actors = {uid, guide}
            lo = 0 if a is None else a + 1
            if (
                relocated_players(raw, times[start], times[c]) & actors
                or not _continuous(fs, rows, actors, start, c)
                or not native_window(
                    raw,
                    rows,
                    actors,
                    start,
                    c,
                    target=uid,
                    output=(times[lo], times[b - 1]),
                )
                or any(
                    _barrier(raw, fs, rows, actors, i, ev) for i in range(start, c + 1)
                )
            ):
                continue
            free = ()
            if a is None:
                free = _opening_support(raw, rows, times, ticks, uid, guide, first, ev)
                if not free:
                    continue
            path = _path(surface, rows, times, uid, guide, a, b, free)
            if not path or not _support(
                raw, rows, times, ticks, uid, a, first, last, b, ev, path
            ):
                continue
            out.append(
                dict(
                    player_uid=uid,
                    guide=guide,
                    reason="isolated_opening_prior"
                    if a is None
                    else "static_remote_prior",
                    start_ms=times[start],
                    end_ms=times[b],
                    points=[
                        dict(video_ms=times[i], position=path[i]) for i in range(lo, b)
                    ],
                )
            )
    return out
