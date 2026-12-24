"""Recover short gaps during close contact with an independently tracked ally."""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous, _guide, _observed
from .physical_paths import _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _candidates, _grid


def _portrait(row, t, uid, evidence):
    """Only an eligible, individually owned detection can establish identity."""
    ids = row[uid]["observation_ids"]
    if len(ids) != 1 or not evidence.allows(t, ids[0], uid):
        return
    shared = [
        p for u, p in row.items() if u != uid and ids[0] in p.get("observation_ids", ())
    ]
    if any(p.get("method") != "v2_visible_team_group" for p in shared):
        return
    d = evidence.detection(t, ids[0])
    if (
        valid_point(d.get("center_plot"))
        and dist(d["center_plot"], row[uid]["position"]) <= 1
        and 0.4 <= d.get("detector_score", 0) <= 1
    ):
        # A visible group may guide the interior spatially. It contributes
        # no identity vote and cannot establish either endpoint.
        return {} if shared else d.get("visual_identity_scores", {})


def _pair(fs, rows, times, uid, guide, a, b, evidence):
    if not _guide(fs, rows, uid, guide, a, b):
        return
    seen = {}
    for i in range(a, b + 1):
        p = rows[i][guide]
        if not _observed(p) or not valid_minimap_frame(fs[i]):
            continue
        scores = _portrait(rows[i], times[i], guide, evidence)
        if scores is None:
            return
        own = scores.get(guide, 0)
        seen[i] = own if all(v < own for u, v in scores.items() if u != guide) else 0
    if sum(0.55 <= v <= 1 for v in seen.values()) < max(3, len(seen) / 2):
        return
    # A blended portrait can favour the nearby ally. In that case require
    # a distinct strong observation of that ally on the very same tick.
    confirmed = False
    for i in (a, b):
        if not 0.55 <= seen.get(i, 0) <= 1:
            return
        scores = _portrait(rows[i], times[i], uid, evidence)
        if not scores or not 0.2 <= scores.get(uid, 0) <= 1:
            return
        if scores.get(guide, 0) > 2 * scores[uid] or any(
            v >= scores[uid] for u, v in scores.items() if u not in (uid, guide)
        ):
            return
        if scores[uid] >= 0.5 and scores[uid] > scores.get(guide, 0):
            confirmed = True
    if confirmed:
        return len(seen)


def _bridge(rows, times, live, uid, a, b):
    """Retain existing group positions and use them to join the gap smoothly."""
    valid = [i for i in range(a, b + 1) if live[i]]
    path = {i: rows[i][uid].get("position") for i in valid}
    gaps = [j for j, i in enumerate(valid) if path[i] is None]
    if not gaps or gaps[-1] - gaps[0] + 1 != len(gaps):
        return
    missing = [valid[j] for j in gaps]
    if times[missing[-1]] - times[missing[0]] < 150 or any(
        rows[i][uid].get("observation_ids") for i in missing
    ):
        return
    if any(xy is not None and not valid_point(xy) for xy in path.values()):
        return
    left, right = valid[gaps[0] - 1], valid[gaps[-1] + 1]
    if any(
        dist(path[i], path[j]) > _SPEED * (times[j] - times[i])
        for i, j in ((a, b), (left, right))
    ):
        return
    for i in missing:
        f = (times[i] - times[left]) / (times[right] - times[left])
        path[i] = [x + (y - x) * f for x, y in zip(path[left], path[right])]
    return path, missing


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, ts = _grid(raw, route, source)
    detections = dict(zip(ts, ticks))
    fs = route["frames"]
    live = [valid_minimap_frame(f) for f in fs]
    evidence = None
    out = []
    for uid, player in roster.items():
        team = player.get("team_uid")
        if not team:
            continue
        allies = [
            u for u, p in roster.items() if u != uid and p.get("team_uid") == team
        ]
        seen = (i for i, row in enumerate(rows) if _observed(row[uid]))
        for a, b in pairwise(seen):
            if not 300 <= times[b] - times[a] <= 2500 or not live[a] or not live[b]:
                continue
            bridge = _bridge(rows, times, live, uid, a, b)
            if not bridge:
                continue
            path, missing = bridge
            # A downstream route may have dropped an original observation.
            # An empty solved slot alone does not authorize replacing it.
            if any(
                p.get("position") is not None
                or p.get("observation_ids")
                or p.get("method") == "native_teleport_occluded"
                or rows[i][uid].get("method") == "native_teleport_occluded"
                for i in missing
                for p in raw["frames"][i]["players"]
                if p["player_uid"] == uid
            ):
                continue
            if evidence is None:
                evidence = portrait_evidence(raw)
            if any(
                live[i] != valid_minimap_frame(raw["frames"][i])
                or any(
                    not evidence.allows(times[i], oid, uid)
                    for oid in rows[i][uid].get("observation_ids", ())
                )
                for i in range(a, b + 1)
            ):
                continue
            if any(
                score >= 0.05 and dist(xy, path[i]) > 3.5
                for i in missing
                if times[i] in detections
                for xy, score in _candidates(
                    detections[times[i]], uid, team, rows[i], evidence
                )
            ):
                continue
            guides = []
            for u in allies:
                if not all(
                    dist(rows[i][u]["position"], pos) <= 3.5
                    for i, pos in path.items()
                    if _observed(rows[i][u])
                ):
                    continue
                count = _pair(fs, rows, times, uid, u, a, b, evidence)
                if count:
                    guides.append((u, count))
            if len(guides) != 1:
                continue
            guide, count = guides[0]
            actors = {uid, guide}
            if (
                not _continuous(fs, rows, actors, a, b)
                or relocated_players(raw, times[a], times[b]) & actors
                or any(
                    protected_player(rows[i][u])
                    for i in range(a, b + 1)
                    for u in actors
                )
                or not native_window(
                    raw,
                    rows,
                    actors,
                    a,
                    b,
                    target=uid,
                    output=(times[missing[0]], times[missing[-1]]),
                )
            ):
                continue
            out.append(
                dict(
                    player_uid=uid,
                    guide=guide,
                    measured_ticks=count,
                    start_ms=times[a],
                    end_ms=times[b],
                    reason="bracketed_team_contact",
                    points=[dict(video_ms=times[i], position=path[i]) for i in missing],
                )
            )
    return out
