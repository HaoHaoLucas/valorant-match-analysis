"""Follow independently visible Yoru portraits after a stale location prior.

A jump is a discontinuity. Never connect the old location to the first
new portrait, or infer the time of the ability from the length of the gap.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _limit_motion, _observed
from .physical_paths import _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _fill, _grid


def _owned(row, t, uid, evidence):
    """Require exclusive ownership even when a weak first box opens a track."""
    p = row[uid]
    if not _observed(p) or len(p["observation_ids"]) != 1:
        return
    oid = p["observation_ids"][0]
    if not evidence.allows(t, oid, uid) or any(
        oid in other.get("observation_ids", ()) for u, other in row.items() if u != uid
    ):
        return
    d = evidence.detection(t, oid)
    if (
        d.get("visual_team_uid") == evidence.teams[uid]
        and valid_point(d.get("center_plot"))
        and dist(d["center_plot"], p["position"]) <= 1
        and 0.25 <= d.get("detector_score", 0) <= 1
    ):
        return d


def _confirmed(rows, times, uid, a, b, evidence):
    start = _owned(rows[a], times[a], uid, evidence)
    if not start or _identity_vote(start, uid) < 0.7:
        return
    # Separation from another player may initially yield a low portrait
    # score. Confirm the new track with two strong independent observations.
    count = 0
    for i in range(b, len(times)):
        if times[i] - times[b] > 500:
            return
        if i > b and (
            rows[i][uid].get("break_before") or rows[i][uid].get("boundary_reason")
        ):
            return
        if not _observed(rows[i][uid]):
            continue
        d = _owned(rows[i], times[i], uid, evidence)
        if not d or dist(rows[i][uid]["position"], rows[b][uid]["position"]) > 3:
            return
        if _identity_vote(d, uid) >= 0.7:
            count += 1
            if count == 2:
                return i


def _arrival(raw, rows, times, detections, uid, a, b, evidence):
    track, original = [], {}
    for i in range(a + 1, b):
        players = raw["frames"][i]["players"]
        native = next((p for p in players if p["player_uid"] == uid), None)
        if native is None:
            return
        for d in detections.get(times[i], ()):
            score = _identity_vote(d, uid)
            if score < 0.5 or d.get("visual_team_uid") != evidence.teams[uid]:
                continue
            oid = d.get("detection_id")
            xy = d.get("center_plot")
            if (
                not valid_point(xy)
                or not 0.5 <= d.get("detector_score", 0) <= 1
                or not evidence.allows(times[i], oid, uid)
                or any(oid in p.get("observation_ids", ()) for p in rows[i].values())
                or any(
                    oid in p.get("observation_ids", ())
                    for p in players
                    if p["player_uid"] != uid
                )
            ):
                return
            if track:
                j, prev, _ = track[-1]
                dt = times[i] - times[j]
                if not 0 < dt <= 200 or dist(prev, xy) > 0.6 + _SPEED * dt:
                    return
            elif times[i] - times[a] > 500 or dist(xy, rows[a][uid]["position"]) < 20:
                return
            track.append((i, xy, score))
            if (
                native.get("observation_ids") == [oid]
                and native.get("position") == xy
                and native.get("identity_status") == "assigned"
                and native.get("position_source") == "observed"
            ):
                original[i] = xy
        if (
            native.get("position") is not None or native.get("observation_ids")
        ) and i not in original:
            return
    if (
        len(track) >= 6
        and len(original) >= 3
        and track[0][0] in original
        and sum(score >= 0.8 for _, _, score in track) >= 4
        and times[track[-1][0]] - times[track[0][0]] >= 400
    ):
        return track, original


def _escort(rows, times, path, ally, last, b, evidence):
    # A companion supports the occlusion spatially, never as a substitute
    # identity. Require independent direct readings throughout the overlap.
    seen = []
    for i in range(last, b + 1):
        if rows[i][ally].get("break_before") or rows[i][ally].get("boundary_reason"):
            return False
        if not _observed(rows[i][ally]):
            continue
        d = _owned(rows[i], times[i], ally, evidence)
        if not d or dist(rows[i][ally]["position"], path[i]) > 3:
            return False
        if _identity_vote(d, ally) >= 0.6:
            seen.append(i)
    return len(seen) >= 3 and all(
        times[j] - times[i] <= 200 for i, j in pairwise([last, *seen, b])
    )


def _window(raw, fs, rows, times, detections, uid, a, b, evidence):
    end = _confirmed(rows, times, uid, a, b, evidence)
    if end is None:
        return
    arrival = _arrival(raw, rows, times, detections, uid, a, b, evidence)
    if not arrival:
        return
    track, original = arrival
    first, last = track[0][0], track[-1][0]
    right = rows[b][uid]["position"]
    dt = times[b] - times[last]
    if dt > 2500 or dist(track[-1][1], right) > _SPEED * dt:
        return
    path = _fill([*track, (b, right, 0)], times)
    guide = None
    actors = {uid}
    if dt > 200:
        guides = [
            u
            for u, team in evidence.teams.items()
            if u != uid
            and team == evidence.teams[uid]
            and _escort(rows, times, path, u, last, b, evidence)
        ]
        if len(guides) != 1:
            return
        guide = guides[0]
        actors.add(guide)
    if (
        not _continuous(fs, rows, actors, a, end)
        or relocated_players(raw, times[a], times[end]) & actors
        or any(
            not valid_minimap_frame(fs[i])
            or not valid_minimap_frame(raw["frames"][i])
            or any(protected_player(rows[i][u]) for u in actors)
            for i in range(a, end + 1)
        )
        or not native_window(
            raw, rows, actors, a, end, target=uid, output=(times[first], times[b - 1])
        )
    ):
        return
    points = [dict(video_ms=times[i], position=path[i]) for i in range(first, b)]
    points[0]["break_before"] = True
    if _limit_motion(
        points[1:], (times[first], path[first]), (times[b], right)
    ) and all(points[i - first]["position"] == xy for i, xy in original.items()):
        return dict(
            player_uid=uid,
            guide=guide,
            reason="portal_portrait_return",
            measured_ticks=len(track),
            start_ms=times[first],
            end_ms=times[b],
            points=points,
        )


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    evidence = None
    out = []
    for uid, person in roster.items():
        if teleport_agent(person.get("agent")) != "yoru" or not person.get("team_uid"):
            continue
        seen = (i for i, row in enumerate(rows) if _observed(row[uid]))
        for a, b in pairwise(seen):
            old, new = rows[a][uid], rows[b][uid]
            if (
                not 500 <= times[b] - times[a] <= 6000
                or dist(old["position"], new["position"]) < 20
                or new.get("boundary_reason") != "unsupported_prior_reacquisition"
                or not new.get("break_before")
                or new.get("identity_status") != "assigned"
                or any(
                    p.get("method") != "v2_last_or_next_location"
                    or p.get("position_source") != "prior_only"
                    or p.get("position") != old["position"]
                    or p.get("observation_ids")
                    or p.get("identity_status") == "assigned"
                    or p.get("break_before")
                    or p.get("boundary_reason")
                    for p in (rows[i][uid] for i in range(a + 1, b))
                )
            ):
                continue
            if evidence is None:
                evidence = portrait_evidence(raw)
                detections = {tick["video_ms"]: tick["detections"] for tick in ticks}
            w = _window(
                raw, route["frames"], rows, times, detections, uid, a, b, evidence
            )
            if w:
                out.append(w)
    return out
