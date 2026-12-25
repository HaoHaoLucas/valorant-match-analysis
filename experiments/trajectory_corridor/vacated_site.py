"""Follow a second visible center as an identified pair leaves a stale prior.

Use only the same continuous observer shot, ending at the last separate
detection. A later reacquisition or a death is never used as an endpoint.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point

from .drift_prior import _barrier
from .fast_contact import _owned
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _clear, _repair, _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _grid, _fill


def _windows(rows, times, u):
    for first, row in enumerate(rows):
        if first < 2 or row[u].get("method") != "vacated_prior_site":
            continue
        a = first - 1
        while a >= 0 and rows[a][u].get("method") == "v2_last_or_next_location":
            a -= 1
        if a < 0 or a == first - 1 or times[first] - times[a] > 2500:
            continue
        p = rows[a][u]
        if not (
            _observed(p)
            and p.get("identity_status") == "assigned"
            and p.get("position_source") in ("tracked", "observed")
            and p["observation_ids"] == [row[u].get("rejected_prior_id")]
        ):
            continue
        for i in range(a + 1, len(rows)):
            q = rows[i][u]
            if (
                times[i] - times[a] > 2500
                or times[i] - times[first] > 1000
                or q.get("boundary_reason")
                or q.get("observation_ids")
            ):
                break
            if q.get("method") == "v2_last_or_next_location":
                if (
                    q.get("break_before")
                    and rows[i - 1][u].get("position") is not None
                    or q.get("position") != p["position"]
                    or q.get("position_source") != "prior_only"
                    or q.get("identity_status") != "ambiguous"
                ):
                    break
            elif (
                q.get("method") != "vacated_prior_site"
                or q.get("position") is not None
                or q.get("identity_status") != "unassigned"
                or q.get("rejected_prior_id") != p["observation_ids"][0]
            ):
                break
        else:
            i = len(rows)
        if i > first + 2:
            yield a, first, i - 1


def _contacts(raw, rows, times, ticks, ev, u, v, a, first, end):
    # While the pair overlaps, an unclaimed secondary detection can look
    # more like the front portrait. Require distinct centers and support
    # for the hidden portrait both before and after the prior is withdrawn.
    team = ev.teams[u]
    hits = []
    for i in range(a + 1, end + 1):
        t = times[i]
        guide = rows[i][v].get("position")
        if not valid_point(guide):
            break
        native = raw["frames"][i]["players"]
        claimed = {
            oid
            for p in (*native, *rows[i].values())
            for oid in p.get("observation_ids", ())
        }
        for d in ticks.get(t, ()):
            oid = d["detection_id"]
            center = d.get("center_plot")
            if not valid_point(center):
                return
            gap = dist(center, guide)
            vote = _identity_vote(d, u)
            if vote >= 0.5 and ev.allows(t, oid, u) and gap > 4:
                return
            if (
                oid in claimed
                or d.get("visual_team_uid") != team
                or gap > 4
                or not 0.3 <= d.get("detector_score", 0) <= 1
            ):
                continue
            if not _ordinary(d) or not ev.allows(t, oid, u) or gap < 0.75:
                return
            if hits:
                j, old, _ = hits[-1]
                if (
                    i == j
                    or t - times[j] > 1500
                    or dist(old, center) > 1 + _SPEED * (t - times[j])
                ):
                    return
            hits.append((i, center, vote))
    early = [k for k in hits if k[0] < first]
    late = [k for k in hits if rows[k[0]][u]["method"] == "vacated_prior_site"]
    if (
        all(len(g) >= 3 and max(k[2] for k in g) >= 0.01 for g in (early, late))
        and times[early[0][0]] - times[a] <= 200
        and times[late[-1][0]] - times[late[0][0]] >= 200
    ):
        return [k for k in hits if k[0] <= late[-1][0]]


def _path(surface, rows, times, u, v, a, hits):
    b = hits[-1][0]

    def guide(i):
        return rows[i][v]["position"]

    # Interpolate the relative offset so the pair follows the same turns.
    knots = [(a, rows[a][u]["position"], 0), *hits]
    offsets = _fill(
        [(i, [x - y for x, y in zip(pos, guide(i))], score) for i, pos, score in knots],
        times,
    )
    xy = [[x + y for x, y in zip(guide(i), offsets[i])] for i in range(a, b + 1)]
    xy[0] = rows[a][u]["position"]
    if not all(map(valid_point, xy)):
        return
    # Both endpoints of a repair are fixed. Guard the return to an
    # existing position even when no gap remains after the final contact.
    if b + 1 < len(rows):
        next_player = rows[b + 1][u]
        end = next_player.get("position")
        if (
            end is not None
            and not next_player.get("break_before")
            and (
                not valid_point(end)
                or dist(xy[-1], end) > _SPEED * (times[b + 1] - times[b])
                or not _clear(surface, xy[-1], end)
            )
        ):
            return
    fixed = _repair(surface, times[a : b + 1], xy)
    if (
        fixed
        and all(dist(fixed[0][i - a], center) <= 1.5 for i, center, _ in hits)
        and all(dist(pos, guide(i)) <= 4 for i, pos in enumerate(fixed[0], a))
    ):
        return [
            dict(video_ms=times[i], position=pos)
            for i, pos in enumerate(fixed[0][1:], a + 1)
        ]


def _confirmed(raw, fs, rows, times, ev, allies, u, v, strong, a, b):
    actors = {u, v}
    owned = [a]
    for i in range(strong, b + 1):
        row = rows[i]
        native = {p["player_uid"]: p for p in raw["frames"][i]["players"]}
        if _barrier(raw, fs, rows, actors, i, ev):
            return False
        for q in actors:
            if any(frame[q].get("life_state") != "alive" for frame in (row, native)):
                return False
            if q == u and i > a:
                continue
            p = row[q]
            if (
                not valid_point(p.get("position"))
                or i > strong
                and (
                    p.get("break_before")
                    or p.get("boundary_reason")
                    or dist(p["position"], rows[i - 1][q]["position"]) > 1
                )
            ):
                return False
        if i <= a:
            continue
        n = native[u]
        if (
            n.get("position") is not None
            or n.get("observation_ids")
            or n.get("identity_status") != "unassigned"
        ):
            return False
        for w in allies:
            if w == v or row[w].get("life_state") == "dead":
                continue
            if (
                not valid_point(row[w].get("position"))
                or dist(row[w]["position"], row[v]["position"]) < 6
            ):
                return False
        if _owned(ev, row, times[i], v):
            owned.append(i)
    return all(times[j] - times[i] <= 200 for i, j in pairwise([*owned, b]))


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
    for u, r in roster.items():
        team = r.get("team_uid")
        allies = [v for v, q in roster.items() if v != u and q.get("team_uid") == team]
        if (
            not team
            or not r.get("agent")
            or any(
                (roster[v].get("agent") or "").casefold() == r["agent"].casefold()
                for v in allies
            )
        ):
            continue
        for a, first, end in _windows(rows, times, u):
            if ev is None:
                ev = portrait_evidence(raw)
                ticks = {q["video_ms"]: q["detections"] for q in obs}
                surface = load(source, fs)
                if surface is None:
                    return []
            strong = next(
                (
                    i
                    for i in range(a, -1, -1)
                    if times[a] - times[i] <= 250
                    and _owned(ev, rows[i], times[i], u, 0.7)
                ),
                None,
            )
            guides = [
                v
                for v in allies
                if _owned(ev, rows[a], times[a], v)
                and dist(rows[a][v]["position"], rows[a][u]["position"]) <= 4
            ]
            if strong is None or len(guides) != 1:
                continue
            v = guides[0]
            actors = {u, v}
            hits = _contacts(raw, rows, times, ticks, ev, u, v, a, first, end)
            if not hits:
                continue
            b = hits[-1][0]
            if (
                relocated_players(raw, times[strong], times[b]) & actors
                or not _continuous(fs, rows, actors, strong, b)
                or not native_window(
                    raw,
                    rows,
                    actors,
                    strong,
                    b,
                    target=u,
                    output=(times[a + 1], times[b]),
                )
            ):
                continue
            if not _confirmed(raw, fs, rows, times, ev, allies, u, v, strong, a, b):
                continue
            points = _path(surface, rows, times, u, v, a, hits)
            if points:
                out.append(
                    dict(
                        player_uid=u,
                        guide=v,
                        start_ms=times[a],
                        end_ms=times[b],
                        reason="vacated_pair_contact",
                        points=points,
                    )
                )
    return out
