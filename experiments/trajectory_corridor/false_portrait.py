"""Review contradictory portrait assignments without transferring identities."""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from . import portal_return
from .fast_contact import _owned
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _repair
from .recovery_guards import (
    exclusive_guide,
    native_window,
    portrait_evidence,
    relocated_players,
)
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _free(d, row, players):
    oid = d["detection_id"]
    return not any(
        oid in p.get("observation_ids", ()) for p in (*row.values(), *players)
    )


def _persistent(xy, ticks, ev, start, end):
    before, after = [], []
    for t, ds in ticks.items():
        if (
            t < start - 3000
            or start <= t <= end
            or t > end + 3000
            or ev.blocked(min(t, start), max(t, end))
        ):
            continue
        if any(
            _ordinary(d)
            and 0.5 <= d.get("detector_score", 0) <= 1
            and valid_point(d.get("center_plot"))
            and dist(d["center_plot"], xy) <= 0.7
            and ev.detection(t, d["detection_id"]) is not None
            for d in ds
        ):
            (before if t < start else after).append(t)
    return all(
        len(hits) >= 8 and hits[-1] - hits[0] >= 1000 for hits in (before, after)
    )


def _clear_decoy(raw, rows, times, ticks, ev, surface, u, a, b):
    """Require repeated, uniquely assigned native observations of the arrival.

    A supplementary portrait match at a persistent off-surface marker may
    vote for the same player. Suppress only that unclaimed and unreachable
    vote in the local proposal, keeping the original capture for all vetoes.
    """
    clean = {}
    hits = 0
    for i in range(a + 1, b):
        t = times[i]
        ds = ticks.get(t)
        if not ds:
            continue
        players = raw["frames"][i]["players"]
        p = next((p for p in players if p["player_uid"] == u), None)
        if (
            not p
            or p.get("identity_status") != "assigned"
            or p.get("position_source") != "observed"
            or len(p.get("observation_ids", ())) != 1
        ):
            return
        oid = p["observation_ids"][0]
        d = ev.detection(t, oid)
        if not (
            d
            and ev.allows(t, oid, u)
            and _ordinary(d)
            and valid_point(d.get("center_plot"))
            and d["center_plot"] == p.get("position")
            and surface.distance_at(p["position"]) <= 0.55
            and _identity_vote(d, u) >= 0.9
            and 0.75 <= d.get("detector_score", 0) <= 1
            and d.get("visual_team_uid") == ev.teams[u]
        ):
            return
        hits += 1
        for other in ds:
            if other is d or _identity_vote(other, u) < 0.5:
                continue
            xy = other.get("center_plot")
            if not (
                other.get("native_portrait_evidence")
                and _ordinary(
                    {k: v for k, v in other.items() if k != "native_portrait_evidence"}
                )
                and ev.allows(t, other["detection_id"], u)
                and _free(other, rows[i], players)
                and valid_point(xy)
                and dist(xy, p["position"]) >= 20
                and surface.distance_at(xy) > 1
                and _persistent(xy, ticks, ev, times[a], times[b])
            ):
                return
            clean.setdefault(t, list(ds)).remove(other)
    if clean and hits >= 8:
        return {**ticks, **clean}


def _returns(raw, fs, rows, times, ticks, ev, surface, u):
    seen = (i for i, r in enumerate(rows) if _observed(r[u]))
    for a, b in pairwise(seen):
        if (
            500 <= times[b] - times[a] <= 6000
            and dist(rows[a][u]["position"], rows[b][u]["position"]) >= 20
            and rows[b][u].get("boundary_reason") == "unsupported_prior_reacquisition"
            and all(
                row[u].get("position_source") == "prior_only" for row in rows[a + 1 : b]
            )
        ):
            clean = _clear_decoy(raw, rows, times, ticks, ev, surface, u, a, b)
            if clean:
                proposal = portal_return._window(
                    raw, fs, rows, times, clean, u, a, b, ev
                )
                if proposal:
                    yield dict(proposal, reason="arrival_with_static_decoy")


def _mirror_span(rows, times, u, v, b, ev):
    """The disputed track is co-located with the same agent on the other team."""
    occupied = [i for i in range(b + 1) if rows[i][u].get("position") is not None]
    if not occupied or occupied[0] == 0 or occupied[-1] == b:
        return
    a, c = occupied[0], occupied[-1]
    if len(occupied) != c - a + 1 or not 800 <= times[c] - times[a] <= 3500:
        return
    if not all(
        rows[i][u].get("method") == "unsupported_identity_prior"
        and not rows[i][u].get("observation_ids")
        for i in [*range(a), *range(c + 1, b + 1)]
    ):
        return
    opponent = []
    for i in range(a, c + 1):
        p = rows[i][u]
        q = rows[i][v]
        if (
            not valid_point(p["position"])
            or not valid_point(q.get("position"))
            or dist(p["position"], q["position"]) > 2
            or (i > a and p.get("break_before"))
            or p.get("boundary_reason")
            or p.get("method")
            not in ("v2_bracket", "v2_last_or_next_location", "v2_track_assignment")
        ):
            return
        if not _observed(p):
            if p.get("observation_ids"):
                return
            continue
        if len(p["observation_ids"]) != 1:
            return
        oid = p["observation_ids"][0]
        d = ev.detection(times[i], oid)
        if (
            not d
            or not _ordinary(d)
            or not (ev.allows(times[i], oid, v) or ev.allows(times[i], oid, u))
            or any(
                oid in r.get("observation_ids", ())
                for q, r in rows[i].items()
                if q != u
            )
            or not valid_point(d.get("center_plot"))
            or dist(d["center_plot"], p["position"]) > 1
        ):
            return
        if (
            ev.allows(times[i], oid, v)
            and d.get("visual_team_uid") == ev.teams[v]
            and _identity_vote(d, v) >= 0.8
        ):
            opponent.append(i)
    if (
        len(opponent) >= 3
        and sum(_owned(ev, rows[i], times[i], v) for i in range(a)) >= 2
    ):
        return a, c


def _votes(raw, rows, times, ticks, ev, surface, u, guide, b):
    votes = []
    for i in range(b + 1):
        xy = rows[i][guide]["position"]
        if not valid_point(xy):
            return
        t = times[i]
        for d in ticks.get(t, ()):
            score = _identity_vote(d, u)
            if (
                score < 0.05
                or d.get("visual_team_uid") != ev.teams[u]
                or not _free(d, rows[i], raw["frames"][i]["players"])
            ):
                continue
            p = d.get("center_plot")
            if not valid_point(p):
                return
            if surface.distance_at(p) > 1 and score < 0.2:
                continue
            if (
                not _ordinary(d)
                or not ev.allows(t, d["detection_id"], u)
                or dist(xy, p) > 3
                or not 0.5 <= d.get("detector_score", 0) <= 1
                or votes
                and votes[-1][0] == i
            ):
                return
            votes.append((i, p, score))
    return votes


def _native_anchor(raw, rows, times, ev, u, guide, b):
    """Check every original assignment and require a distinct native anchor.

    The detector must have assigned the missing portrait beside the proposed
    companion independently of both the disputed track and the free votes.
    """
    confirmed = False
    for i in range(b + 1):
        players = raw["frames"][i]["players"]
        p = next(q for q in players if q["player_uid"] == u)
        ids = p.get("observation_ids", ())
        if not ids and p.get("position") is None:
            continue
        if (
            len(ids) != 1
            or p.get("position_source") != "observed"
            or p.get("identity_status") != "assigned"
            or not valid_point(p.get("position"))
            or any(
                ids[0] in q.get("observation_ids", ()) for q in players if q is not p
            )
        ):
            return False
        if (
            ids == rows[i][u].get("observation_ids")
            and p["position"] == rows[i][u]["position"]
        ):
            continue
        d = ev.detection(times[i], ids[0])
        if not (
            d
            and _ordinary(d)
            and _free(d, rows[i], ())
            and ev.allows(times[i], ids[0], u)
            and d.get("visual_team_uid") == ev.teams[u]
            and _identity_vote(d, u) >= 0.8
            and 0.4 <= d.get("detector_score", 0) <= 1
            and d.get("center_plot") == p["position"]
            and dist(p["position"], rows[i][guide]["position"]) <= 2
        ):
            return False
        confirmed = True
    return confirmed


def _opening(raw, fs, rows, times, ticks, ev, surface, u, v, allies):
    end = next((i for i, f in enumerate(fs) if not valid_minimap_frame(f)), len(fs))
    if not end or end == len(fs) or not 2000 <= times[end - 1] - times[0] <= 6500:
        return
    b = end - 1
    span = _mirror_span(rows, times, u, v, b, ev)
    if not span:
        return
    a, c = span
    actors = {u, v, *allies}
    if (
        len(allies) != 4
        or not _continuous(fs, rows, actors, 0, b)
        or relocated_players(raw, times[0], times[b]) & actors
        or any(
            not valid_minimap_frame(raw["frames"][i])
            or any(
                q.get("method") == "native_teleport_occluded"
                for q in raw["frames"][i]["players"]
                if q["player_uid"] in actors
            )
            or any(
                rows[i][q].get("boundary_reason")
                or protected_player(rows[i][q])
                or rows[i][q].get("method") == "native_teleport_occluded"
                for q in actors
            )
            for i in range(b + 1)
        )
        or not native_window(
            raw, rows, actors, 0, b, target=u, output=(times[0], times[b])
        )
    ):
        return
    guides = []
    for q in allies:
        seen = [i for i in range(b + 1) if _owned(ev, rows[i], times[i], q)]
        if (
            len(seen) < 8
            or any(times[j] - times[i] > 450 for i, j in pairwise([0, *seen, b]))
            or any(rows[i][q].get("break_before") for i in range(1, b + 1))
        ):
            return
        votes = _votes(raw, rows, times, ticks, ev, surface, u, q, b)
        if votes and len(votes) >= 6 and max(p for _, _, p in votes) >= 0.7:
            guides.append((q, votes))
    if len(guides) != 1:
        return
    guide, votes = guides[0]
    if not all(exclusive_guide(raw, rows[i], i, guide, ev) for i in range(b + 1)):
        return
    if not _native_anchor(raw, rows, times, ev, u, guide, b):
        return
    if (
        sum(a <= i <= c for i, _, _ in votes) < 4
        or sum(i > c for i, _, _ in votes) < 2
        or times[b] - times[votes[-1][0]] > 700
        or times[votes[0][0]] - times[0] > 1500
    ):
        return
    path = [row[guide]["position"] for row in rows[: b + 1]]
    if any(dist(path[i], rows[i][u]["position"]) < 10 for i in range(a, c + 1)):
        return
    repaired = _repair(surface, times[: b + 1], path)
    if not repaired or any(dist(repaired[0][i], p) > 3 for i, p, _ in votes):
        return
    return dict(
        player_uid=u,
        guide=guide,
        reason="opening_mirror_collision",
        start_ms=times[0],
        end_ms=times[b],
        measured_ticks=len(votes),
        points=[
            dict(video_ms=times[i], position=list(p)) for i, p in enumerate(repaired[0])
        ],
    )


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not route["frames"]
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    fs = route["frames"]
    ev = None
    result = []
    for u, p in roster.items():
        team = p.get("team_uid")
        agent = (p.get("agent") or "").casefold()
        if not team or not agent:
            continue
        mirror = [
            q
            for q, r in roster.items()
            if r.get("team_uid")
            and r["team_uid"] != team
            and (r.get("agent") or "").casefold() == agent
        ]
        portal = teleport_agent(agent) == "yoru"
        opening = (
            len(mirror) == 1
            and not teleport_agent(agent)
            and rows[0][u].get("method") == "unsupported_identity_prior"
        )
        if not (portal or opening) or not any(
            row[u].get("method") == "v2_last_or_next_location" for row in rows
        ):
            continue
        if ev is None:
            ev = portrait_evidence(raw)
            ticks = {
                t["video_ms"]: t["detections"]
                for t in observations
                if valid_minimap_frame(t)
            }
            surface = load(source, fs)
            if surface is None:
                return []
        if portal:
            result.extend(_returns(raw, fs, rows, times, ticks, ev, surface, u))
        if opening:
            allies = {
                q for q, r in roster.items() if q != u and r.get("team_uid") == team
            }
            proposal = _opening(
                raw, fs, rows, times, ticks, ev, surface, u, mirror[0], allies
            )
            if proposal:
                result.append(proposal)
    return result
