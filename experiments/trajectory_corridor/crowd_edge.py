"""One-sided crowd estimates at a shot, round or named life boundary.

An independently identified player must separate from a compact group or
enter it before disappearing. No positions on the far side are used.
"""

from itertools import combinations, groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load as load_surface
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous
from .opening_bootstrap import _confirmation, _vote
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _boundary(frames, rows, uid, i, step):
    if not 0 <= i < len(rows):
        return "round"
    if (
        step == 1
        and rows[i][uid].get("life_state") == "dead"
        and rows[i][uid].get("life_source") == "named_opponent_killfeed"
    ):
        return "death"
    # A single invalid layout frame can precede the actual camera cut.
    for j in (i, i + step):
        if not 0 <= j < len(rows) or valid_minimap_frame(frames[j]):
            break
        if frames[j].get("cut") or frames[j].get("validity", {}).get("cut"):
            return "cut"
    return None


def _edges(frames, rows, uid):
    def blank(i):
        return (
            valid_minimap_frame(frames[i])
            and rows[i][uid]["position"] is None
            and rows[i][uid].get("life_state") in ("alive", "unknown")
        )

    for missing, group in groupby(range(len(rows)), blank):
        if not missing:
            continue
        gap = list(group)
        a, b = gap[0], gap[-1]
        left, right = (
            _boundary(frames, rows, uid, a - 1, -1),
            _boundary(frames, rows, uid, b + 1, 1),
        )
        if bool(left) == bool(right) or len(gap) < 4:
            continue
        step = 1 if left else -1
        anchor = (b if left else a) + step
        if not valid_minimap_frame(frames[anchor]):
            anchor += step
        if 0 <= anchor < len(rows) and valid_point(rows[anchor][uid]["position"]):
            yield gap, anchor, left or right


def _previous(rows, times, evidence, uid, anchor):
    """Walk a continuous contact back to two exclusive portrait assignments."""
    first = None
    for i in range(anchor, -1, -1):
        p = rows[i][uid]
        if (
            times[anchor] - times[i] > 4500
            or not valid_point(p["position"])
            or dist(rows[anchor][uid]["position"], p["position"]) > 4.5
        ):
            break
        if (
            p.get("identity_status") == "assigned"
            and _vote(evidence, times[i], p, uid, 0.6)
            and not any(
                p["observation_ids"][0] in q.get("observation_ids", ())
                for v, q in rows[i].items()
                if v != uid
            )
        ):
            if first is not None and times[first] - times[i] <= 500:
                return i
            first = i
    return None


def _support(rows, times, evidence, by_time, uid, path, min_wins):
    """Extra detections must be unclaimed. An opposing identity elsewhere vetoes."""
    nearby = set()
    wins = set()
    for i, xy in path.items():
        t = times[i]
        for d in by_time.get(t, ()):
            oid = d["detection_id"]
            if not evidence.allows(t, oid, uid) or not valid_point(
                d.get("center_plot")
            ):
                continue
            scores = d.get("visual_identity_scores", {})
            own = scores.get(uid, 0)
            distance = dist(d["center_plot"], xy)
            if own >= 0.45 and distance > 4:
                return False
            if (
                distance > 3
                or d.get("visual_team_uid") != evidence.teams[uid]
                or not 0.25 <= d.get("detector_score", 0) <= 1
                or any(oid in p.get("observation_ids", ()) for p in rows[i].values())
            ):
                continue
            nearby.add(i)
            if 0.02 <= own <= 1 and all(
                0 <= v < own / 2 for u, v in scores.items() if u != uid
            ):
                wins.add(i)
    return (
        len(nearby) >= 3
        and times[max(nearby)] - times[min(nearby)]
        >= 0.4 * (times[max(path)] - times[min(path)])
        and len(wins) >= min_wins
    )


def _cluster(rows, times, ev, uid, peers, gap, anchor, by_time):
    start = gap[0]
    contact = rows[anchor][uid]["position"]
    # Multiple overlapping portraits cannot select a unique escort. Keep
    # the centroid only when the entire cluster remains close to separation.
    guides = []
    for v in peers:
        coords = [rows[i][v]["position"] for i in gap]
        if not all(valid_point(p) and dist(p, contact) <= 4 for p in coords) or any(
            dist(x, y) > 1.5 for x, y in pairwise(coords)
        ):
            continue
        obs = [times[i] for i in gap if _vote(ev, times[i], rows[i][v], v, 0.2)]
        if (
            len(obs) >= max(4, 0.2 * len(gap))
            and max(y - x for x, y in pairwise([times[start], *obs, times[anchor]]))
            <= 850
        ):
            guides.append(v)
    if len(guides) < 2 or any(
        dist(rows[i][v]["position"], rows[i][w]["position"]) > 5
        for i in gap
        for v, w in combinations(guides, 2)
    ):
        return None
    path = {
        i: [
            sum(axis) / len(guides)
            for axis in zip(*(rows[i][v]["position"] for v in guides))
        ]
        for i in gap
    }
    if dist(path[gap[-1]], contact) > 2.5 or not _support(
        rows, times, ev, by_time, uid, path, 0
    ):
        return None
    return guides, path


def _path(rows, times, ev, uid, peers, gap, anchor, confirmed, edge, by_time):
    start, end = gap[0], gap[-1]
    contact = rows[anchor][uid]["position"]
    if anchor > end and edge == "round":
        return _cluster(rows, times, ev, uid, peers, gap, anchor, by_time)

    at = confirmed if edge == "death" else anchor
    guides = [
        v
        for v in peers
        if valid_point(rows[at][v]["position"])
        and dist(rows[at][uid]["position"], rows[at][v]["position"]) <= 3
    ]
    if len(guides) != 1:
        return None
    v = guides[0]
    path = {i: rows[i][v]["position"] for i in gap}
    if not all(valid_point(p) for p in path.values()) or any(
        dist(p, q) > 1.5 for p, q in pairwise(path.values())
    ):
        return None
    if edge == "death":
        # A stale prior cannot identify the companion. Require sustained
        # observed support from the last independent contact until killfeed.
        if dist(contact, path[start]) > 3 and not (
            rows[anchor][uid].get("position_source") == "prior_only"
            and rows[start][uid].get("break_before")
            and anchor == start - 2
        ):
            return None
        history = [
            i for i in range(confirmed, end + 1) if valid_point(rows[i][v]["position"])
        ]
        obs = [times[i] for i in history if _vote(ev, times[i], rows[i][v], v, 0.2)]
        if (
            len(history) < end - confirmed
            or len(obs) < 0.2 * len(history)
            or max(y - x for x, y in pairwise([times[confirmed], *obs, times[end]]))
            > 2200
            or any(
                dist(rows[i][v]["position"], rows[j][v]["position"]) > 1.5
                for i, j in pairwise(history)
            )
        ):
            return None
    elif times[end] - times[start] > 800 or not all(
        dist(p, contact) <= 4 for p in path.values()
    ):
        return None
    elif anchor < start:
        if times[end] - times[anchor] > 400:
            return None
        path = {i: contact for i in gap}
    elif sum(_vote(ev, times[i], rows[i][v], v, 0.2) for i in gap) < 2:
        return None
    required = 3 if anchor < start and edge != "death" else 1
    if not _support(rows, times, ev, by_time, uid, path, required):
        return None
    return guides, path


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
    ev = portrait_evidence(raw)
    by_time = {f["video_ms"]: f["detections"] for f in ticks if valid_minimap_frame(f)}
    native = [{p["player_uid"]: p for p in f["players"]} for f in raw["frames"]]
    if any(
        row.keys() != roster.keys() or len(row) != len(f["players"])
        for row, f in zip(native, raw["frames"])
    ):
        raise ValueError("Inconsistent native roster")
    windows = []
    for uid, person in roster.items():
        team = person.get("team_uid")
        if not team or not person.get("agent"):
            continue
        peers = [v for v, p in roster.items() if v != uid and p.get("team_uid") == team]
        for gap, anchor, edge in _edges(frames, rows, uid):
            start, end = gap[0], gap[-1]
            if times[end] - times[start] > 4000 or (
                (anchor > end or edge == "round") and teleport_agent(person["agent"])
            ):
                continue
            if any(
                native[i][uid].get("position") is not None
                or native[i][uid].get("method") == "native_teleport_occluded"
                or rows[i][uid].get("method") == "native_teleport_occluded"
                or rows[i][uid].get("identity_status") == "assigned"
                or native[i][uid].get("identity_status") == "assigned"
                or rows[i][uid].get("observation_ids")
                or native[i][uid].get("observation_ids")
                for i in gap
            ):
                continue
            # An earlier or later witness cannot override a veto on the
            # actual observation from which the estimate is extended.
            if any(
                not ev.allows(times[anchor], oid, uid)
                for oid in rows[anchor][uid].get("observation_ids", ())
            ):
                continue
            confirmed = (_confirmation if anchor > end else _previous)(
                rows, times, ev, uid, anchor
            )
            if confirmed is None:
                continue
            a, b = min(start, confirmed), max(end, confirmed)
            found = _path(
                rows, times, ev, uid, peers, gap, anchor, confirmed, edge, by_time
            )
            if not found:
                continue
            guides, path = found
            actors = [uid, *guides]
            if (
                set(actors) & relocated_players(raw, times[a], times[b])
                or not _continuous(frames, rows, actors, a, b)
                or not native_window(
                    raw,
                    rows,
                    actors,
                    a,
                    b,
                    target=uid,
                    output=(times[start], times[end]),
                )
                or any(
                    valid_minimap_frame(frames[i])
                    != valid_minimap_frame(raw["frames"][i])
                    or any(protected_player(rows[i][q]) for q in actors)
                    for i in range(a, b + 1)
                )
            ):
                continue
            windows.append(
                dict(
                    player_uid=uid,
                    guides=guides,
                    start_ms=times[start],
                    end_ms=times[end],
                    reason="crowd_" + edge,
                    points=[
                        dict(video_ms=times[i], position=list(p))
                        for i, p in path.items()
                    ],
                )
            )
    if not windows:
        return []
    surface = load_surface(source, frames)
    return [
        w
        for w in windows
        if surface is not None
        and all(surface.distance_at(p["position"]) <= 0.55 for p in w["points"])
    ]
