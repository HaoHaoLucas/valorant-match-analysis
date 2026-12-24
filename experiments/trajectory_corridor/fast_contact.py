"""Recover empty Neon samples supported by a measured crowd crossing.

A closing shot needs two independent detections of the runner before the
cut. The other case requires two owned portraits in the same shot.
"""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load as load_surface
from src.vod_enrichment.trajectory_team_paths import valid_point

from .crowd_edge import _boundary
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _bad, _repair
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _owned(ev, row, t, u, threshold=0.5):
    p = row[u]
    if (
        not _observed(p)
        or p.get("identity_status") != "assigned"
        or len(p["observation_ids"]) != 1
    ):
        return False
    oid = p["observation_ids"][0]
    if not ev.allows(t, oid, u) or any(
        oid in q.get("observation_ids", ()) for v, q in row.items() if v != u
    ):
        return False
    d = ev.detection(t, oid)
    scores = d.get("visual_identity_scores", {})
    own = scores.get(u, 0)
    return (
        d.get("visual_team_uid") == ev.teams[u]
        and valid_point(d.get("center_plot"))
        and dist(d["center_plot"], p["position"]) <= 1
        and 0.3 <= d.get("detector_score", 0) <= 1
        and threshold <= own <= 1
        and all(v < own for k, v in scores.items() if k != u)
    )


def _anchor(rows, times, u, index, step, limit):
    for i in range(index + step, len(rows) if step > 0 else -1, step):
        if abs(times[i] - times[index]) > limit:
            break
        p = rows[i][u]
        if _observed(p):
            return i
        if p.get("observation_ids") or (
            p["position"] is not None and p.get("position_source") != "prior_only"
        ):
            break


def _gaps(rows, frames, times, u):
    def empty(i):
        p = rows[i][u]
        return (
            valid_minimap_frame(frames[i])
            and p["position"] is None
            and p.get("identity_status") == "unassigned"
            and p["life_state"] in ("alive", "unknown")
        )

    for missing, indices in groupby(range(len(rows)), empty):
        if not missing:
            continue
        gap = list(indices)
        lo, hi = gap[0], gap[-1]
        if not 500 <= times[hi] - times[lo] <= 4000:
            continue
        a = _anchor(rows, times, u, lo, -1, 750)
        if a is None:
            continue
        if _boundary(frames, rows, u, hi + 1, 1) == "cut":
            if times[hi] - times[lo] >= 1000:
                yield gap, a, hi
            continue
        b = _anchor(rows, times, u, hi, 1, 2000)
        if b is not None and 2500 <= times[b] - times[a] <= 4500:
            yield gap, a, b


def _line(times, knots):
    path = {}
    for (a, p), (b, q) in pairwise(knots):
        for i in range(a, b + 1):
            fraction = (times[i] - times[a]) / (times[b] - times[a])
            path[i] = [x + (y - x) * fraction for x, y in zip(p, q)]
    return path


def _forward(a, b, c, d):
    return sum((y - x) * (w - z) for x, y, z, w in zip(a, b, c, d)) > 0


def _support(rows, times, ev, allies, path, indices):
    """Require one consistently observed companion through this leg."""
    matches = []
    for v in allies:
        near = [
            i
            for i in indices
            if _owned(ev, rows[i], times[i], v)
            and dist(path[i], rows[i][v]["position"]) <= 3.5
        ]
        if (
            len(near) >= max(4, len(indices) * 0.25)
            and max(
                times[j] - times[i]
                for i, j in pairwise([indices[0], *near, indices[-1]])
            )
            <= 350
        ):
            matches.append(v)
    return matches


def _crossing(raw, rows, times, ev, u, allies, gap, a, b, ticks):
    """Resolve the hand-off using only measurements on this side of the cut."""
    votes = []
    for i in gap:
        for d in ticks.get(times[i], ()):
            oid = d["detection_id"]
            scores = d.get("visual_identity_scores", {})
            own = scores.get(u, 0)
            if (
                d.get("visual_team_uid") == ev.teams[u]
                and ev.allows(times[i], oid, u)
                and valid_point(d.get("center_plot"))
                and 0.5 <= d.get("detector_score", 0) <= 1
                and 0.1 <= own <= 1
                and all(1.5 * v < own for k, v in scores.items() if k != u)
                and not any(
                    oid in p.get("observation_ids", ())
                    for p in (*rows[i].values(), *raw["frames"][i]["players"])
                )
            ):
                if votes and votes[-1][0] == i:
                    return
                votes.append((i, d["center_plot"], own))
    if len(votes) < 2 or max(score for _, _, score in votes) < 0.5:
        return
    m, p, _ = votes[0]
    n, q, _ = votes[-1]
    start = rows[a][u]["position"]
    if not (
        100 <= times[n] - times[m] <= 600
        and 0 < times[b] - times[n] <= 1500
        and dist(start, p) >= 4
        and dist(p, q) >= 0.4
        and _forward(start, p, p, q)
    ):
        return
    head = _line(times, [(a, start), (m, p), (n, q)])
    first = _support(rows, times, ev, allies, head, range(a, m + 1))
    if len(first) != 1:
        return
    options = []
    for v in allies:
        if v == first[0] or not _owned(ev, rows[n], times[n], v):
            continue
        last = next(
            (i for i in range(b, n, -1) if _owned(ev, rows[i], times[i], v)), None
        )
        if last is None or times[b] - times[last] > 120:
            continue
        end = rows[last][v]["position"]
        if not _forward(p, q, q, end) or not _forward(
            p, q, rows[n][v]["position"], end
        ):
            continue
        path = {**head, **_line(times, [(n, q), (b, end)])}
        if _support(rows, times, ev, [v], path, range(m, b + 1)):
            options.append((path, [*first, v]))
    if len(options) == 1:
        return options[0]


def _proposal(raw, rows, times, frames, ev, ticks, surface, u, allies, gap, a, b):
    if not _owned(ev, rows[a], times[a], u) or not _continuous(frames, rows, [u], a, b):
        return
    if b == gap[-1]:
        result = _crossing(raw, rows, times, ev, u, allies, gap, a, b, ticks)
        if not result:
            return
        path, guides = result
        if _bad(surface, times[a : b + 1], list(path.values())):
            return
    else:
        if not _owned(ev, rows[b], times[b], u, 0.8):
            return
        p, q = rows[a][u]["position"], rows[b][u]["position"]
        if dist(p, q) < 8:
            return
        path = _line(times, [(a, p), (b, q)])
        result = _repair(surface, times[a : b + 1], list(path.values()))
        if not result:
            return
        path = dict(enumerate(result[0], a))
        guides = _support(rows, times, ev, allies, path, gap)
        if len(guides) != 1:
            return
    actors = {u, *guides}
    if (
        actors & relocated_players(raw, times[a], times[b])
        or not _continuous(frames, rows, actors, a, b)
        or not native_window(
            raw, rows, actors, a, b, target=u, output=(times[gap[0]], times[gap[-1]])
        )
    ):
        return
    for i in range(a, b + 1):
        nf = raw["frames"][i]
        if valid_minimap_frame(frames[i]) != valid_minimap_frame(nf) or any(
            protected_player(rows[i][v]) for v in actors
        ):
            return
        native = next(p for p in nf["players"] if p["player_uid"] == u)
        target = rows[i][u]
        if any(
            p.get("method") == "native_teleport_occluded"
            for p in (*nf["players"], *rows[i].values())
            if p["player_uid"] in actors
        ):
            return
        if gap[0] <= i <= gap[-1] and (
            native.get("position") is not None
            or native.get("identity_status") == "assigned"
            or native.get("observation_ids")
            or target.get("observation_ids")
        ):
            return
        for d in ticks.get(times[i], ()):
            if (
                ev.allows(times[i], d["detection_id"], u)
                and d.get("visual_identity_scores", {}).get(u, 0) >= 0.1
                and valid_point(d.get("center_plot"))
                and dist(path[i], d["center_plot"]) > 3.5
            ):
                return
    return dict(
        player_uid=u,
        guides=guides,
        start_ms=times[a],
        end_ms=times[b],
        reason="fast_contact_handoff" if b == gap[-1] else "fast_contact_bracket",
        points=[dict(video_ms=times[i], position=path[i]) for i in gap],
    )


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    frames = route["frames"]
    out = []
    ev = None
    for u, person in roster.items():
        if (person.get("agent") or "").casefold() != "neon" or not person.get(
            "team_uid"
        ):
            continue
        allies = [
            v
            for v, p in roster.items()
            if u != v and p.get("team_uid") == person["team_uid"]
        ]
        for gap, a, b in _gaps(rows, frames, times, u):
            if ev is None:
                surface = load_surface(source, frames)
                if surface is None:
                    return []
                ev = portrait_evidence(raw)
                ticks = {
                    f["video_ms"]: f["detections"]
                    for f in observations
                    if valid_minimap_frame(f)
                }
            proposal = _proposal(
                raw, rows, times, frames, ev, ticks, surface, u, allies, gap, a, b
            )
            if proposal:
                out.append(proposal)
    return out
