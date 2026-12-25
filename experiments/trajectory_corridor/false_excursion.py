"""Review clusters of unreachable portraits followed by a stale position.

A high portrait score is insufficient when the same identity is visible
along a physically feasible alternative. Never reuse another player's box.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed
from .physical_paths import _repair, _SPEED
from .portal_return import _owned
from .recovery_guards import (
    exclusive_guide,
    native_window,
    portrait_evidence,
    relocated_players,
)
from .surface_companion import _identity_vote
from .weak_observation import _fill, _grid


def _spans(fs, rows, times, u):
    seen = [i for i, row in enumerate(rows) if _observed(row[u])]
    for k, (a, m) in enumerate(pairwise(seen)):
        left = rows[a][u]["position"]
        duration = times[m] - times[a]
        if not 150 <= duration <= 2500 or dist(left, rows[m][u]["position"]) <= max(
            8, 2 + _SPEED * duration
        ):
            continue
        for j in range(k + 3, len(seen)):
            n = seen[j]
            if times[n] - times[m] > 1600:
                break
            b = n + 1
            while (
                b < len(rows)
                and rows[b][u].get("position_source") == "prior_only"
                and times[b] - times[n] <= 4000
            ):
                b += 1
            if b == len(rows) or times[b - 1] - times[n] < 1000:
                continue
            if _observed(rows[b][u]):
                if dist(rows[b][u]["position"], rows[n][u]["position"]) <= max(
                    8, 1 + _SPEED * (times[b] - times[n])
                ):
                    break
                yield a, m, n, b, False
            elif fs[b].get("validity", {}).get("cut") and not valid_minimap_frame(
                fs[b]
            ):
                yield a, m, n, b - 1, True
            break


def _supports(raw, rows, times, ticks, u, v, a, m, b, ev, surface):
    """Independent votes along the local path, including inside the excursion."""
    near = []
    guide = []
    for i in range(a, b + 1):
        ally = rows[i][v]
        xy = ally.get("position")
        if (
            not valid_point(xy)
            or not exclusive_guide(raw, rows[i], i, v, ev)
            or ally.get("boundary_reason")
            or (i > a and ally.get("break_before"))
        ):
            return
        d = _owned(rows[i], times[i], v, ev)
        if d and _identity_vote(d, v) >= 0.6 and d["detector_score"] >= 0.4:
            guide.append(i)
        if i in (a, b):
            continue
        for d in ticks.get(times[i], ()):
            oid = d["detection_id"]
            pos = d.get("center_plot")
            score = _identity_vote(d, u)
            if (
                d.get("visual_team_uid") != ev.teams[u]
                or not valid_point(pos)
                or score < 0.25
                or not 0.3 <= d.get("detector_score", 0) <= 1
                or dist(pos, xy) > 3.5
                or surface.distance_at(pos) > 0.55
                or not ev.allows(times[i], oid, u)
                or any(oid in p.get("observation_ids", ()) for p in rows[i].values())
                or any(
                    oid in p.get("observation_ids", ())
                    for p in raw["frames"][i]["players"]
                    if p["player_uid"] != u
                )
            ):
                continue
            if near and near[-1][0] == i:
                return
            near.append((i, pos, score))
    if (
        len(guide) >= 6
        and max(times[j] - times[i] for i, j in pairwise([a, *guide, b])) <= 450
        and len(near) >= 3
        and sum(i >= m for i, _, _ in near) >= 2
        and max(score for _, _, score in near) >= 0.4
    ):
        return near


def _reachable(rows, times, u, v, left, b, cut, near, surface):
    # Retain the last existing local position and avoid bending the path
    # through every detector jitter. Check all votes against the final path.
    anchors = [(left, rows[left][u]["position"], 1)]
    for i, xy, score in near:
        if (
            i > left
            and times[i] - times[anchors[-1][0]] >= 200
            and (cut or times[b] - times[i] >= 200)
        ):
            anchors.append((i, xy, score))
    if cut:
        # Without a right endpoint only follow the verified companion, and
        # never use information from the far side of the camera change.
        i = anchors[-1][0]
        if times[b] - times[i] > 3000:
            return
        anchors.extend(
            (j, rows[j][v]["position"], 0)
            for j in range(i + 1, b + 1)
            if times[j] - times[i] >= 650 or j == b
        )
    else:
        anchors.append((b, rows[b][u]["position"], 1))
    positions = _fill(anchors, times)
    path = [positions[i] for i in range(left, b + 1)]
    if not all(map(valid_point, path)):
        return
    result = _repair(surface, times[left : b + 1], path)
    if not result:
        return
    path = result[0]
    if any(
        dist(pos, rows[i][v]["position"]) > 3.5 for i, pos in enumerate(path, left)
    ) or any(dist(path[i - left], xy) > 1.5 for i, xy, _ in near if i > left):
        return
    return [
        dict(video_ms=times[i], position=path[i - left])
        for i in range(left + 1, b + int(cut))
    ]


def _window(raw, fs, rows, times, ticks, u, agent, a, m, n, b, cut, ev, surface):
    left = m - 1
    while (
        left > a
        and rows[left][u].get("method") == "unsupported_identity_prior"
        and rows[left][u]["position"] is None
    ):
        left -= 1
    if (
        not valid_point(rows[left][u]["position"])
        or not _owned(rows[a], times[a], u, ev)
        or (not cut and not _owned(rows[b], times[b], u, ev))
        or (left != a and rows[left][u].get("position_source") != "prior_only")
        or surface.distance_at(rows[left][u]["position"]) > 0.55
        or (not cut and surface.distance_at(rows[b][u]["position"]) > 0.55)
    ):
        return
    for i in range(a, b + 1):
        player = rows[i][u]
        if player.get("boundary_reason") not in (
            None,
            "unsupported_prior_reacquisition",
        ):
            return
        if left < i < m and (
            player.get("observation_ids")
            or player.get("identity_status") != "unassigned"
            or any(
                p.get("position") is not None or p.get("observation_ids")
                for p in raw["frames"][i]["players"]
                if p["player_uid"] == u
            )
        ):
            return
    for i in range(m, b + int(cut)):
        p = rows[i][u]
        if i > n:
            if (
                p.get("method") != "v2_last_or_next_location"
                or p.get("observation_ids")
                or p.get("position") != rows[n][u]["position"]
            ):
                return
        elif not _observed(p) and (
            p.get("method") not in ("v2_bracket", "v2_last_or_next_location")
            or p.get("observation_ids")
        ):
            return
    far = [i for i in range(m, n + 1) if _observed(rows[i][u])]
    if not all(
        (d := _owned(rows[i], times[i], u, ev))
        and not any(
            d["detection_id"] in p.get("observation_ids", ())
            for p in raw["frames"][i]["players"]
            if p["player_uid"] != u
        )
        and dist(rows[i][u]["position"], rows[a][u]["position"]) > 8
        for i in far
    ):
        return
    outside = all(surface.distance_at(rows[i][u]["position"]) > 1 for i in far)
    if not outside and (
        teleport_agent(agent)
        or cut
        or not all(
            _identity_vote(_owned(rows[i], times[i], u, ev), u) >= 0.55 for i in (a, b)
        )
    ):
        return
    if cut and (
        teleport_agent(agent)
        or _identity_vote(_owned(rows[a], times[a], u, ev), u) < 0.7
    ):
        return
    candidates = []
    for v, team in ev.teams.items():
        if team != ev.teams[u] or v == u:
            continue
        if not all(
            valid_point(rows[i][v]["position"])
            and dist(rows[i][v]["position"], rows[i][u]["position"]) <= 3.5
            for i in ((a, left) if cut else (a, left, b))
        ):
            continue
        near = _supports(raw, rows, times, ticks, u, v, a, m, b, ev, surface)
        if near:
            candidates.append((v, near))
    if len(candidates) != 1:
        return
    v, near = candidates[0]
    if teleport_agent(agent) and (
        len(far) < 4
        or len(near) < 4
        or not any(i < m and score >= 0.4 for i, _, score in near)
        or not any(i > n and score >= 0.4 for i, _, score in near)
    ):
        return
    if not outside and sum(m <= i <= n and score >= 0.6 for i, _, score in near) < 3:
        return
    actors = {u, v}
    if (
        relocated_players(raw, times[a], times[b]) & actors
        or not _continuous(fs, rows, actors, a, b)
        or not native_window(
            raw,
            rows,
            actors,
            a,
            b,
            target=u,
            output=(times[left + 1], times[b if cut else b - 1]),
        )
        or any(
            not valid_minimap_frame(fs[i])
            or not valid_minimap_frame(raw["frames"][i])
            or any(protected_player(rows[i][q]) for q in actors)
            or any(
                p.get("method") == "native_teleport_occluded"
                or p.get("life_state") != "alive"
                for p in (*raw["frames"][i]["players"], *rows[i].values())
                if p["player_uid"] in actors
            )
            for i in range(a, b + 1)
        )
    ):
        return
    points = _reachable(rows, times, u, v, left, b, cut, near, surface)
    if points:
        for i, point in enumerate(points, left + 1):
            native = next(
                p for p in raw["frames"][i]["players"] if p["player_uid"] == u
            )
            if native.get("identity_status") == "assigned":
                xy = native.get("position")
                if (
                    not valid_point(xy)
                    or any(
                        not ev.allows(times[i], oid, u)
                        for oid in native.get("observation_ids", ())
                    )
                    or (
                        dist(xy, point["position"]) > 1.5
                        and not (
                            _observed(rows[i][u])
                            and native.get("observation_ids")
                            == rows[i][u]["observation_ids"]
                            and dist(xy, rows[i][u]["position"]) <= 1
                        )
                    )
                ):
                    return
        return dict(
            player_uid=u,
            guide=v,
            reason="unreachable_portrait_cluster",
            start_ms=times[left],
            end_ms=times[b],
            measured_ticks=len(near),
            points=points,
        )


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
    for u, person in roster.items():
        if not person.get("team_uid") or not person.get("agent"):
            continue
        for window in _spans(fs, rows, times, u):
            if ev is None:
                surface = load(source, fs)
                if surface is None:
                    return []
                ev = portrait_evidence(raw)
                ticks = {t["video_ms"]: t.get("detections", ()) for t in obs}
            proposal = _window(
                raw, fs, rows, times, ticks, u, person["agent"], *window, ev, surface
            )
            if proposal:
                out.append(proposal)
    return out
