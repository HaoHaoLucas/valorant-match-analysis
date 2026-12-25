"""Review an opening stack from the last teammate to separate.

Only an unoccupied portrait can identify the separating player. Other
team members must all be accounted for during the split. The preceding
stack contributes a position estimate, never an individual observation.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load as load_surface
from src.vod_enrichment.trajectory_team_paths import valid_point

from .fast_contact import _line, _owned
from .mirrored_brackets import _continuous
from .physical_paths import _repair
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _empty(p):
    return (
        p.get("position") is None
        and not p.get("observation_ids")
        and not p.get("position_candidates")
        and p.get("identity_status") == "unassigned"
        and p.get("life_state") in ("alive", "unknown")
        and p.get("method") != "native_teleport_occluded"
        and not p.get("boundary_reason")
    )


def _vote(d, u):
    scores = d.get("visual_identity_scores", {})
    own = scores.get(u, 0)
    if 0 < own <= 1 and all(0 <= s < own / 2 for v, s in scores.items() if v != u):
        return own
    return 0


def _free(tick, row, native, team):
    used = {
        oid for p in (*row.values(), *native) for oid in p.get("observation_ids", ())
    }
    return [
        d
        for d in tick["detections"]
        if d.get("visual_team_uid") == team
        and d["detection_id"] not in used
        and 0.3 <= d.get("detector_score", 0) <= 1
        and valid_point(d.get("center_plot"))
    ]


def _accounted(ev, t, row, native, allies):
    live = 0
    for v in allies:
        if all(
            p.get("life_state") == "dead"
            and p.get("life_source") == "named_opponent_killfeed"
            for p in (row[v], native[v])
        ):
            continue
        if (
            row[v].get("life_state") != "alive"
            or native[v].get("life_state") != "alive"
            or not _owned(ev, row, t, v)
            or any(
                row[v]["observation_ids"][0] in p.get("observation_ids", ())
                for q, p in native.items()
                if q != v
            )
        ):
            return False
        live += 1
    return live >= 2


def _split(raw, rows, times, ev, u, allies, free):
    # Weak identity votes require repeated wins, a unique high-confidence
    # team box, and independent ownership of all remaining live portraits.
    track = []
    for i, boxes in free.items():
        t = times[i]
        candidates = [d for d in boxes if d["detector_score"] >= 0.75]
        if any(d["detector_score"] < 0.75 and _vote(d, u) >= 0.04 for d in boxes):
            track = []
            continue
        native = {p["player_uid"]: p for p in raw["frames"][i]["players"]}
        if (
            len(candidates) != 1
            or not _vote(candidates[0], u)
            or not ev.allows(t, candidates[0]["detection_id"], u)
            or not _accounted(ev, t, rows[i], native, allies)
        ):
            track = []
            continue
        d = candidates[0]
        xy = d["center_plot"]
        if track and (
            times[i] - times[track[-1][0]] > 120 or dist(track[-1][1], xy) > 1
        ):
            track = []
        track.append((i, xy, _vote(d, u)))
        if (
            len(track) >= 5
            and t - times[track[0][0]] >= 300
            and max(s for _, _, s in track) >= 0.04
        ):
            return track


def _guide(rows, times, ev, u, v, track, free):
    a, xy, _ = track[0]
    b = track[-1][0]
    path = [row[v]["position"] for row in rows[: b + 1]]
    if (
        not all(valid_point(p) for p in path)
        or dist(path[a], xy) > 3
        or dist(path[b], track[-1][1]) <= max(2, dist(path[a], xy))
        or any(dist(p, q) > 1.5 for p, q in pairwise(path))
        or any(
            row[v].get("break_before") or row[v].get("boundary_reason")
            for row in rows[1 : b + 1]
        )
    ):
        return False
    votes = [times[i] for i in range(b + 1) if _owned(ev, rows[i], times[i], v)]
    if (
        len(votes) < max(3, 0.2 * (b + 1))
        or votes[1] - times[0] > 500
        or max(y - x for x, y in pairwise([times[0], *votes, times[b]])) > 500
    ):
        return False
    # Do not extrapolate the stack backwards along a moving player with
    # no evidence of other portraits nearby.
    contact = [
        i
        for i, boxes in free.items()
        if i < a
        and any(
            ev.allows(times[i], d["detection_id"], u)
            and dist(path[i], d["center_plot"]) <= 3.5
            for d in boxes
        )
    ]
    return (
        len(contact) >= 6
        and times[contact[0]] - times[0] <= 4000
        and all(dist(path[0], p) <= 1.5 for p in path[: contact[0] + 1])
        and all(times[j] - times[i] <= 650 for i, j in pairwise([*contact, a]))
    )


def _proposal(raw, frames, rows, times, ticks, ev, u, allies, surface):
    free = {
        i: _free(tick, rows[i], raw["frames"][i]["players"], ev.teams[u])
        for i, tick in ticks.items()
    }
    track = _split(raw, rows, times, ev, u, allies, free)
    if not track:
        return
    a = track[0][0]
    b = track[-1][0]
    if times[a] - times[0] < 4000 or times[b] - times[a] > 1000:
        return
    guides = [v for v in allies if _guide(rows, times, ev, u, v, track, free)]
    if len(guides) != 1:
        return
    v = guides[0]
    if (
        not _continuous(frames, rows, [u, v], 0, b)
        or relocated_players(raw, times[0], times[b]) & {u, v}
        or relocated_players(raw, times[a], times[b]) & set(allies)
        or any(
            p.get("method") == "native_teleport_occluded"
            for i in range(b + 1)
            for p in [rows[i][v], *raw["frames"][i]["players"]]
            if p["player_uid"] == v
        )
        or any(protected_player(row[q]) for row in rows[: b + 1] for q in (u, v))
        or not native_window(
            raw, rows, [u, v], 0, b, target=u, output=(times[0], times[b])
        )
    ):
        return
    # Require a distinct identity vote in the approach as well. Keep the
    # handoff short and reject paths incompatible with the map or speed.
    prior = [
        (i, d["center_plot"])
        for i, boxes in free.items()
        if 250 <= times[a] - times[i] <= 1200
        for d in boxes
        if _vote(d, u) >= 0.04 and ev.allows(times[i], d["detection_id"], u)
    ]
    if not prior or len({i for i, _ in prior}) != len(prior):
        return
    m, p = prior[-1]
    if dist(rows[m][v]["position"], p) > 3.5:
        return
    start = bisect_left(times, times[m] - 750)
    knots = [(m, p), *((i, x) for i, x, _ in track)]
    leg = _line(times, [(start, rows[start][v]["position"]), *knots])
    path = [row[v]["position"] for row in rows[:start]] + list(leg.values())
    repaired = _repair(surface, times[: b + 1], path)
    if not repaired:
        return
    path = repaired[0]
    if any(dist(path[i], x) > 1 for i, x in knots):
        return
    for i, tick in ticks.items():
        if i > b:
            break
        for d in tick["detections"]:
            if (
                ev.allows(times[i], d["detection_id"], u)
                and d.get("visual_identity_scores", {}).get(u, 0) >= 0.04
                and (
                    not valid_point(d.get("center_plot"))
                    or dist(path[i], d["center_plot"]) > 2
                )
            ):
                return
    return dict(
        player_uid=u,
        guide=v,
        reason="opening_stack_split",
        measured_ticks=len(track),
        start_ms=times[0],
        end_ms=times[b],
        points=[dict(video_ms=times[i], position=p) for i, p in enumerate(path)],
    )


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not route["frames"]
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    frames = route["frames"]
    result = []
    ev = None
    for u, person in roster.items():
        team = person.get("team_uid")
        agent = person.get("agent")
        allies = [v for v, p in roster.items() if v != u and p.get("team_uid") == team]
        if (
            not team
            or not agent
            or any(
                (roster[v].get("agent") or "").casefold() == agent.casefold()
                for v in allies
            )
        ):
            continue
        indices = {}
        for i, t in enumerate(times):
            if (
                t - times[0] > 11000
                or not _empty(rows[i][u])
                or not valid_minimap_frame(frames[i])
                or not valid_minimap_frame(raw["frames"][i])
            ):
                break
            native = raw["frames"][i]["players"]
            if (
                len(native) != len(roster)
                or {p["player_uid"] for p in native} != roster.keys()
                or not _empty(next(p for p in native if p["player_uid"] == u))
            ):
                break
            indices[t] = i
        if not indices or times[len(indices) - 1] - times[0] < 4000:
            continue
        if ev is None:
            ev = portrait_evidence(raw)
            surface = load_surface(source, frames)
            if surface is None:
                return []
        by_index = {
            indices[t["video_ms"]]: t for t in ticks if t["video_ms"] in indices
        }
        proposal = _proposal(raw, frames, rows, times, by_index, ev, u, allies, surface)
        if proposal:
            result.append(proposal)
    return result
