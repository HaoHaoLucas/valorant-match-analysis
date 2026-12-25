"""Localize a stationary fifth portrait after the last position expires.

A weak identity vote is usable only when four other players are accounted
for independently. Leave positions before and after the run unassigned.
"""

from itertools import groupby
from math import dist
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous
from .physical_paths import _clear, _SPEED
from .portal_return import _owned
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _gaps(rows, times, u):
    def empty(i):
        p = rows[i][u]
        return p.get("method") == "expired_observer_prior" and p.get("position") is None

    for missing, block in groupby(range(len(rows)), empty):
        if not missing:
            continue
        ids = list(block)
        a = ids[0] - 1
        if a < 0 or times[ids[-1]] - times[ids[0]] < 1000:
            continue
        p = rows[a][u]
        if (
            p.get("method") == "v2_last_or_next_location"
            and p.get("position_source") == "prior_only"
            and valid_point(p.get("position"))
            and len(p.get("support_ids", ())) == 1
            and p["support_ids"][0]
        ):
            yield a, ids


def _reading(t, tick, row, original, u, team, ev, origin, surface):
    for v in team - {u}:
        d = _owned(row, t, v, ev)
        if (
            not d
            or _identity_vote(d, v) < 0.4
            or d["detector_score"] < 0.5
            or any(
                d["detection_id"] in p.get("observation_ids", ())
                for p in original
                if p["player_uid"] != v
            )
        ):
            return
    used = {
        oid for p in (*row.values(), *original) for oid in p.get("observation_ids", ())
    }
    free = []
    for d in tick["detections"]:
        if (
            d.get("visual_team_uid") != ev.teams[u]
            or not 0.5 <= d.get("detector_score", 0) <= 1
            or d["detection_id"] in used
        ):
            continue
        xy = d.get("center_plot")
        if not valid_point(xy):
            return
        if surface.distance_at(xy) <= 0.55:
            free.append(d)
    if len(free) != 1:
        return
    d = free[0]
    xy = d["center_plot"]
    if (
        not ev.allows(t, d["detection_id"], u)
        or d.get("shared_uids")
        or dist(xy, origin) > 2.75
        or any(dist(xy, row[v]["position"]) <= 1.5 for v in team - {u})
        or any(
            q != u and score > 0.4
            for q, score in d.get("visual_identity_scores", {}).items()
        )
    ):
        return
    return xy, _identity_vote(d, u)


def _runs(raw, rows, times, ticks, u, team, a, idx, ev, surface):
    anchor = rows[a][u]
    run = []
    for i in idx:
        t = times[i]
        if t not in ticks:
            continue
        p = rows[i][u]
        reading = None
        if p.get("rejected_prior_id") == anchor["support_ids"][0]:
            reading = _reading(
                t,
                ticks[t],
                rows[i],
                raw["frames"][i]["players"],
                u,
                team,
                ev,
                anchor["position"],
                surface,
            )
        if run and (not reading or t - times[run[-1][0]] > 200):
            yield run
            run = []
        if reading:
            run.append((i, *reading))
    if run:
        yield run


def _estimate(raw, fs, rows, times, u, team, run, surface):
    a, b = run[0][0], run[-1][0]
    if (
        b + 1 < len(rows)
        and rows[b + 1][u].get("position") is not None
        and not rows[b + 1][u].get("break_before")
    ):
        return
    if (
        len(run) < 12
        or times[b] - times[a] < 750
        or sum(score >= 0.03 for _, _, score in run) < 4
    ):
        return
    center = [median(axis) for axis in zip(*(pos for _, pos, _ in run))]
    if (
        not _clear(surface, center, center)
        or any(dist(center, pos) > 1 for _, pos, _ in run)
        or relocated_players(raw, times[a], times[b]) & team
        or not _continuous(fs, rows, team, a, b)
        or not native_window(
            raw, rows, team, a, b, target=u, output=(times[a], times[b])
        )
    ):
        return
    for i in range(a, b + 1):
        f = raw["frames"][i]
        if (
            rows[i][u].get("rejected_prior_id") != rows[a][u].get("rejected_prior_id")
            or not valid_minimap_frame(f)
            or not valid_minimap_frame(fs[i])
            or any(protected_player(rows[i][q]) for q in team)
            or any(
                (
                    p["player_uid"] == u
                    and (
                        p.get("position") is not None
                        or p.get("observation_ids")
                        or p.get("identity_status") != "unassigned"
                    )
                )
                or (
                    p["player_uid"] in team
                    and p.get("method") == "native_teleport_occluded"
                )
                for p in (*f["players"], *rows[i].values())
            )
        ):
            return
    points = [dict(video_ms=t, position=list(center)) for t in times[a : b + 1]]
    points[0]["break_before"] = True
    return dict(
        player_uid=u,
        reason="stationary_fifth_portrait",
        measured_ticks=len(run),
        start_ms=times[a],
        end_ms=times[b],
        points=points,
    )


def _extension(proposal, earlier, surface):
    """Keep a separate flank only when the shared part confirms the centre."""
    pts = proposal["points"]
    times = {p["video_ms"] for p in pts}
    overlap = [
        w
        for w in earlier
        if w["player_uid"] == proposal["player_uid"]
        and any(p["video_ms"] in times for p in w["points"])
    ]
    if not overlap:
        return proposal
    if len(overlap) != 1 or overlap[0].get("reason") != "weak_portrait_track":
        return
    anchors = {p["video_ms"]: p for p in overlap[0]["points"]}
    seen = [i for i, p in enumerate(pts) if p["video_ms"] in anchors]
    center = pts[0]["position"]
    if (
        len(seen) < 4
        or seen[-1] - seen[0] + 1 != len(seen)
        or any(
            dist(center, anchors[pts[i]["video_ms"]]["position"]) > 0.5
            or anchors[pts[i]["video_ms"]].get("break_before")
            for i in seen
        )
    ):
        return
    if seen[-1] == len(pts) - 1 and seen[0] > 0:
        flank = pts[: seen[0]]
        join = anchors[pts[seen[0]]["video_ms"]]
        edge = flank[-1]
    elif seen[0] == 0 and seen[-1] < len(pts) - 1:
        flank = pts[seen[-1] + 1 :]
        join = anchors[pts[seen[-1]]["video_ms"]]
        edge = flank[0]
    else:
        return
    gap = abs(join["video_ms"] - edge["video_ms"])
    if dist(center, join["position"]) > gap * _SPEED or not _clear(
        surface, center, join["position"]
    ):
        return
    return dict(
        proposal,
        points=flank,
        start_ms=flank[0]["video_ms"],
        end_ms=flank[-1]["video_ms"],
        reason="corroborated_portrait_extension",
    )


def proposals(raw, route, source, *, previous=None):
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
    for u, p in roster.items():
        for a, idx in _gaps(rows, times, u):
            if ev is None:
                surface = load(source, fs)
                if surface is None:
                    return []
                ticks = {t["video_ms"]: t for t in obs}
                ev = portrait_evidence(raw)
            team = {v for v, c in ev.teams.items() if c and c == p.get("team_uid")}
            if len(team) != 5:
                continue
            for run in _runs(raw, rows, times, ticks, u, team, a, idx, ev, surface):
                proposal = _estimate(raw, fs, rows, times, u, team, run, surface)
                if proposal:
                    out.append(proposal)
    if not out:
        return []
    # Only reviewed windows can provide the adjoining endpoint. A
    # rejected candidate proves neither continuity nor an empty interval.
    if previous is None:
        return out
    rejected = {
        (w["player_uid"], p["video_ms"])
        for w in previous["conflicts"]
        for p in w["points"]
    }
    retained = {
        (w["player_uid"], p["video_ms"]): p
        for w in previous["accepted"]
        for p in w["points"]
    }
    indices = {t: i for i, t in enumerate(times)}
    verified = []
    for draft in out:
        uid = draft["player_uid"]
        if any((uid, p["video_ms"]) in rejected for p in draft["points"]):
            continue
        window = _extension(draft, previous["accepted"], surface)
        if not window:
            continue
        last = window["points"][-1]
        i = indices[last["video_ms"]] + 1
        if i < len(times):
            right = retained.get((uid, times[i]))
            if (
                right
                and not right.get("break_before")
                and (
                    dist(last["position"], right["position"])
                    > _SPEED * (times[i] - times[i - 1])
                    or not _clear(surface, last["position"], right["position"])
                )
            ):
                continue
        verified.append(window)
    return verified
