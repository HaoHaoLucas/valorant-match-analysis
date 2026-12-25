"""Estimate the two missing sides of an accepted opening portrait track.

Require a compact moving group, its observed separation, and repeated direct
readings of the missing actor after the group separates. Group positions
are estimates only. Never change a point from the earlier review.
"""

from bisect import bisect_left, bisect_right
from itertools import pairwise, permutations
from math import dist
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from . import opening_overlap as op
from . import weak_observation as weak
from .physical_paths import _repair
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .sustained_overlap import _strong
from .weak_observation import _grid


def _votes(raw, rows, times, ticks, u, ev, surface, stop):
    votes = []
    check = []
    outside = False
    for i, t in enumerate(times[:stop]):
        tick = ticks.get(t)
        if not tick:
            continue
        used = {
            oid
            for p in (*rows[i].values(), *raw["frames"][i]["players"])
            for oid in p.get("observation_ids", ())
        }
        for d in tick["detections"]:
            oid = d["detection_id"]
            own = d.get("visual_identity_scores", {}).get(u, 0)
            if own < 0.03 or not ev.allows(t, oid, u):
                continue
            xy = d.get("center_plot")
            if not valid_point(xy):
                return
            score = d.get("detector_score", 0)
            # Tolerate one weak unclaimed symbol well outside playable terrain.
            # A second identity vote there makes this interval ambiguous.
            if (
                0 < score < 0.7
                and own < 0.5
                and oid not in used
                and surface.distance_at(xy) > 5
            ):
                if outside and own >= 0.04:
                    return
                outside = outside or own >= 0.04
                continue
            if oid in used and op._vote(d, u) >= 0.03:
                return
            check.append((i, xy))
            if (
                oid in used
                or d.get("visual_team_uid") != ev.teams[u]
                or not 0.5 <= score <= 1
            ):
                continue
            vote = op._vote(d, u)
            if vote >= 0.03:
                if votes and votes[-1][0] == i:
                    return
                votes.append((i, xy, vote, score))
    middle = [p for p in votes if times[stop] - times[p[0]] > 2000 and p[2] >= 0.04]
    late = [p for p in votes if times[stop] - times[p[0]] <= 2000 and p[3] >= 0.75]
    if len(middle) < 4 or len(late) < 3:
        return
    if (
        sum(v >= 0.1 and s >= 0.75 for _, _, v, s in middle) < 2
        or max(p[2] for p in late) < 0.04
    ):
        return
    for group in (middle, late):
        if times[group[-1][0]] - times[group[0][0]] < 250 or any(
            times[j] - times[i] > 600 or dist(x, y) > 2
            for (i, x, *_), (j, y, *_) in pairwise(group)
        ):
            return
    if times[middle[0][0]] - times[0] > 6000 or times[stop] - times[late[-1][0]] > 1000:
        return
    return middle, late, check


def _formation(rows, times, ev, allies, stop, middle, late):
    def xy(i, q):
        return rows[i][q]["position"]

    for q in allies:
        indices = [i for i in range(stop) if _strong(rows[i], times[i], q, ev)]
        if (
            len(indices) < 12
            or sum(times[i] - times[0] < 2000 for i in indices) < 3
            or sum(times[stop] - times[i] < 3000 for i in indices) < 3
        ):
            return
    end = late[0][0]
    fits = []
    for lead, guide, rear, other in permutations(allies):
        if any(dist(xy(i, guide), xy(i, rear)) > 4.5 for i in range(stop)):
            continue
        if any(dist(xy(i, guide), xy(i, lead)) > 5 for i in range(end + 1)):
            continue
        if sum(xy(i, guide) == xy(i, rear) for i in range(stop)) < stop * 0.5:
            continue
        if dist(xy(stop - 1, guide), xy(stop - 1, lead)) < 7:
            continue
        if dist(xy(0, guide), xy(end, guide)) < 8:
            continue
        if any(dist(xy(i, guide), xy(i, other)) < 6 for i in range(middle[0][0], stop)):
            continue
        if any(
            dist(xy(i, guide), x) > 3.5 or dist(xy(i, lead), x) > 3
            for i, x, *_ in middle
        ):
            continue
        if any(min(dist(xy(i, q), x) for q in [guide, rear]) > 4 for i, x, *_ in late):
            continue
        fits.append((lead, guide, rear, other))
    if len(fits) != 1:
        return
    _, guide, rear, _ = fits[0]
    # Shared assignments are not independent evidence. Even when the two rear
    # players merge, their group must have a directly detected portrait.
    seen = []
    for i, t in enumerate(times[:stop]):
        if any(
            d.get("visual_team_uid") == ev.teams[q]
            and ev.allows(t, oid, q)
            and 0.75 <= d.get("detector_score", 0) <= 1
            and valid_point(d.get("center_plot"))
            and dist(xy(i, q), d["center_plot"]) <= 1.5
            and 0.35 <= d.get("visual_identity_scores", {}).get(q, 0) <= 1
            for q in (guide, rear)
            for oid in rows[i][q].get("observation_ids", ())
            if (d := ev.detection(t, oid))
        ):
            seen.append(i)
    if any(times[j] - times[i] > 750 for i, j in pairwise([0, *seen, stop])):
        return
    return fits[0]


def _path(rows, times, surface, u, stop, formation, known, late, check):
    lead, guide, _, _ = formation
    target = rows[stop][u]["position"]
    mid = [
        [0.5 * (x + y) for x, y in zip(row[lead]["position"], row[guide]["position"])]
        for row in rows[:stop]
    ]
    # Median suppresses single-frame reassignment and jitter.
    path = []
    for t in times[:stop]:
        a = bisect_left(times, t - 200)
        b = bisect_right(times, t + 200)
        path.append([median(seq) for seq in zip(*mid[a:b])])
    if dist(path[late[0][0]], target) > 4:
        return
    # Use the formation only until the leading player separates.
    start = late[0][0]
    path = path[:start] + list(
        op._line(times, [(start, path[start]), (stop, target)]).values()
    )
    a, b = min(known), max(known)
    before = bisect_left(times, times[a] - 500)
    after = bisect_right(times, times[b] + 500)
    if not before < a < b < after < start:
        return
    path[before : after + 1] = list(
        op._line(
            times, [(before, path[before]), *known.items(), (after, path[after])]
        ).values()
    )
    repaired = _repair(surface, times[: stop + 1], path)
    if not repaired:
        return
    path = repaired[0]
    if any(dist(path[i], x) > 1e-8 for i, x in known.items()):
        return
    if any(dist(path[i], x) > 2.5 for i, x in check):
        return
    if any(dist(path[i], rows[i][guide]["position"]) > 3.5 for i in range(stop)):
        return
    return path[:-1]


def _accepted(raw, route, source, previous, u, times, stop, middle):
    # An unaccepted weak proposal may have lost arbitration. Require the
    # same complete window on this capture, including both evidence endpoints.
    tracks = [
        w
        for w in previous.get("accepted", ())
        if w.get("player_uid") == u
        and any(p["video_ms"] < times[stop] for p in w["points"])
    ]
    if len(tracks) != 1:
        return
    w = tracks[0]
    if w.get("rule") != "weak_observation" or w.get("reason") != "weak_portrait_track":
        return
    a, b = middle[0][0], middle[-1][0]
    if w.get("start_ms") != times[a] or w.get("end_ms") != times[b]:
        return
    if [p["video_ms"] for p in w["points"]] != times[a : b + 1]:
        return
    if not any(
        p["player_uid"] == u
        and p["reason"] == w["reason"]
        and p["points"] == w["points"]
        for p in weak.proposals(raw, route, source)
    ):
        return
    known = {i: p["position"] for i, p in enumerate(w["points"], a)}
    if any(dist(known[i], x) > 1e-8 for i, x, *_ in middle):
        return
    return known


def _proposal(
    raw, route, source, rows, times, ticks, u, allies, stop, ev, surface, previous
):
    frames = route["frames"]
    p = rows[stop][u]
    if (
        p.get("identity_status") != "ambiguous"
        or p.get("observation_ids")
        or p.get("position_source") != "prior_only"
        or p.get("method") != "v2_last_or_next_location"
        or not valid_point(p.get("position"))
    ):
        return
    actors = [u, *allies]
    # The target needs independent readings in both streams after the opening.
    end = None
    confirmed = []
    for i in range(stop, len(rows)):
        if times[i] - times[stop] > 1000:
            break
        p = rows[i][u]
        if (
            not valid_point(p.get("position"))
            or dist(p["position"], rows[stop][u]["position"]) > 1.5
        ):
            return
        if not _strong(rows[i], times[i], u, ev):
            continue
        q = next((p for p in raw["frames"][i]["players"] if p["player_uid"] == u), {})
        if (
            q.get("position_source") == "observed"
            and q.get("identity_status") == "assigned"
            and q.get("observation_ids") == p["observation_ids"]
            and q.get("position") == p["position"]
        ):
            confirmed.append(i)
        if len(confirmed) == 3:
            end = i
            break
    if not end:
        return
    if not op._continuous(frames, rows, actors, 0, stop - 1) or not op._continuous(
        frames, rows, [u], 0, end
    ):
        return
    if not native_window(
        raw, rows, actors, 0, stop - 1, target=u, output=(times[0], times[stop - 1])
    ) or not native_window(raw, rows, [u], 0, end):
        return
    if relocated_players(raw, times[0], times[end]) & set(actors):
        return
    for i in range(end + 1):
        if not valid_minimap_frame(frames[i]) or not valid_minimap_frame(
            raw["frames"][i]
        ):
            return
        for q in actors if i < stop else [u]:
            p = rows[i][q]
            if (
                op.protected_player(p)
                or p.get("boundary_reason")
                or p.get("method") == "native_teleport_occluded"
            ):
                return
            if q != u and (
                not valid_point(p["position"])
                or i
                and (
                    p.get("break_before")
                    or dist(p["position"], rows[i - 1][q]["position"]) > 1.5
                )
            ):
                return
            native = raw["frames"][i]["players"]
            original = next(x for x in native if x["player_uid"] == q)
            if (
                original.get("boundary_reason")
                or original.get("method") == "native_teleport_occluded"
            ):
                return
            if (
                (q != u or i >= stop)
                and original.get("position") is not None
                and (
                    not valid_point(original["position"])
                    or dist(original["position"], p["position"]) > 2.5
                )
            ):
                return
            if _strong(rows[i], times[i], q, ev) and any(
                p["observation_ids"][0] in x.get("observation_ids", ())
                for x in native
                if x["player_uid"] != q
            ):
                return
            if q == u and i > stop and p.get("break_before"):
                return
        if i < stop:
            q = next(p for p in raw["frames"][i]["players"] if p["player_uid"] == u)
            if not op._empty(q) or not op._empty(rows[i][u]):
                return
    votes = _votes(raw, rows, times, ticks, u, ev, surface, stop)
    if not votes:
        return
    middle, late, check = votes
    formation = _formation(rows, times, ev, allies, stop, middle, late)
    if not formation:
        return
    # The centred median also consumes sightings up to 200 ms beyond
    # the last formation point. Explicit vetoes apply to every input.
    until = min(stop, bisect_right(times, times[late[0][0]] + 200))
    for i in range(until):
        native = raw["frames"][i]["players"]
        for p in (*native, *rows[i].values()):
            q = p["player_uid"]
            if q not in formation[:2]:
                continue
            if p.get("identity_conflict") or p.get("rejected_observation_ids"):
                return
            for oid in p.get("observation_ids", ()):
                if not ev.allows(times[i], oid, q):
                    return
                # A group estimate may refer to the observed teammate.
                # Never reuse an unrelated or explicitly excluded box.
                for other in (*native, *rows[i].values()):
                    v = other["player_uid"]
                    if (
                        v != q
                        and oid in other.get("observation_ids", ())
                        and (
                            v not in allies
                            or not ev.allows(times[i], oid, v)
                            or "group_shared"
                            not in (
                                p.get("position_source"),
                                other.get("position_source"),
                            )
                            and not any(
                                rows[i][who].get("position_source") == "group_shared"
                                and oid in rows[i][who].get("observation_ids", ())
                                for who in (q, v)
                            )
                        )
                    ):
                        return
    known = _accepted(raw, route, source, previous, u, times, stop, middle)
    if not known:
        return
    path = _path(rows, times, surface, u, stop, formation, known, late, check)
    if not path:
        return
    return dict(
        player_uid=u,
        guide=formation[1],
        reason="moving_opening_stack",
        start_ms=times[0],
        end_ms=times[end],
        points=[
            dict(video_ms=times[i], position=p)
            for i, p in enumerate(path)
            if i not in known
        ],
    )


def proposals(raw, route, source, *, previous=None):
    if not previous:
        return []
    eligible = {
        w.get("player_uid")
        for w in previous.get("accepted", ())
        if w.get("rule") == "weak_observation"
        and w.get("reason") == "weak_portrait_track"
    }
    if not eligible:
        return []
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    result = []
    for u, p in roster.items():
        if u not in eligible:
            continue
        stop = next((i for i, row in enumerate(rows) if not op._empty(row[u])), None)
        if not stop or not 6000 <= times[stop] - times[0] <= 15000:
            continue
        team = [q for q, z in roster.items() if z.get("team_uid") == p.get("team_uid")]
        if (
            not p.get("team_uid")
            or len(team) != 5
            or len(
                {
                    roster[q]["agent"].strip().casefold()
                    for q in team
                    if (roster[q].get("agent") or "").strip()
                }
            )
            != 5
        ):
            continue
        surface = load(source, route["frames"])
        if surface is None:
            continue
        proposal = _proposal(
            raw,
            route,
            source,
            rows,
            times,
            {t["video_ms"]: t for t in obs},
            u,
            [q for q in team if q != u],
            stop,
            portrait_evidence(raw),
            surface,
            previous,
        )
        if proposal:
            result.append(proposal)
    return result
