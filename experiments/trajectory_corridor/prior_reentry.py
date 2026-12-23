"""Review abrupt excursions that leave a distant last-known position behind."""

from itertools import combinations, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _limit_motion, _observed, _path
from .recovery_guards import portrait_evidence, relocated_players


def _votes(tick, uid, evidence):
    t = tick["video_ms"]
    for det in tick["detections"]:
        if (
            det.get("visual_team_uid") == evidence.teams[uid]
            and valid_point(det.get("center_plot"))
            and 0.25 <= det.get("detector_score", 0) <= 1
            and evidence.allows(t, det["detection_id"], uid)
        ):
            yield det


def _confirm(ticks, evidence, uid, pos, start, end):
    for i, tick in ticks.items():
        if start <= tick["video_ms"] <= end and any(
            dist(d["center_plot"], pos) <= 4
            and 0.55 <= d.get("visual_identity_scores", {}).get(uid, 0) <= 1
            for d in _votes(tick, uid, evidence)
        ):
            yield i


def _safe(raw, frames, rows, uids, a, b):
    if not _continuous(frames, rows, uids, a, b) or relocated_players(
        raw, frames[a]["video_ms"], frames[b]["video_ms"]
    ) & set(uids):
        return False
    start, end = frames[a]["video_ms"], frames[b]["video_ms"]
    visible = {f["video_ms"] for f in frames[a : b + 1] if valid_minimap_frame(f)}
    if any(
        start <= o["video_ms"] <= end
        and o["video_ms"] in visible
        and not valid_minimap_frame(o)
        for o in raw["observations"]
    ):
        return False
    for i in range(a, b + 1):
        if any(protected_player(rows[i][u]) for u in uids):
            return False
        if any(
            protected_player(p) or p.get("life_state") == "dead"
            for p in raw["frames"][i]["players"]
            if p["player_uid"] in uids
        ):
            return False
    return True


def _guide(rows, frames, uid, ally, a, b):
    seen = []
    last = None
    for i in range(a, b + 1):
        if not valid_minimap_frame(frames[i]):
            continue
        p = rows[i][ally]
        xy = p.get("position")
        if (
            not valid_point(xy)
            or last is not None
            and dist(last, xy) > 1.2
            or i in (a, b)
            and dist(xy, rows[i][uid]["position"]) > 3.5
        ):
            return False
        last = xy
        if _observed(p):
            seen.append(i)
    return bool(seen) and all(
        frames[j]["video_ms"] - frames[i]["video_ms"] <= 500
        for i, j in pairwise([a, *seen, b])
    )


def _bridge(rows, frames, uid, allies, a, b):
    left, right = (rows[i][uid]["position"] for i in (a, b))
    start, end = (frames[i]["video_ms"] for i in (a, b))
    if end - start <= 2000 and dist(left, right) <= 5:
        points = []
        for i in range(a + 1, b):
            if valid_minimap_frame(frames[i]):
                t = frames[i]["video_ms"]
                w = (t - start) / (end - start)
                points.append(
                    dict(
                        video_ms=t,
                        position=[x + w * (y - x) for x, y in zip(left, right)],
                    )
                )
        if _limit_motion(points, (start, left), (end, right)):
            return None, points
    guides = [v for v in allies if _guide(rows, frames, uid, v, a, b)]
    if len(guides) == 1:
        guide = guides[0]
        return guide, _path(frames, rows, uid, guide, [guide], a, (a + b) // 2, b)
    return None, None


def _prefix(raw, frames, rows, times, ticks, evidence, uid, known, pos):
    """Backtrack a weak, stationary opening label only along unclaimed centres."""
    if not known or known[0] != 0 or rows[0][uid]["position_source"] != "prior_only":
        return
    b = next((i for i in known if dist(pos[i], pos[0]) > 1), None)
    if (
        b is None
        or not 1800 <= times[b] - times[0] <= 6000
        or dist(pos[b], pos[0]) < 10
    ):
        return
    exit_player = rows[b][uid]
    if not _observed(exit_player) or exit_player.get("identity_status") != "assigned":
        return
    right = list(_confirm(ticks, evidence, uid, pos[b], times[b], times[b] + 600))
    if len(right) < 5 or not _safe(raw, frames, rows, [uid], 0, right[4]):
        return
    if any(rows[i][uid].get("identity_status") == "assigned" for i in range(b)):
        return
    if any(_confirm(ticks, evidence, uid, pos[0], times[0], times[b])):
        return
    track = []
    votes = []
    for i, tick in ticks.items():
        if i >= b:
            break
        owners = {oid for p in rows[i].values() for oid in p["observation_ids"]}
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for d in tick["detections"]
        ):
            return
        options = []
        for d in _votes(tick, uid, evidence):
            xy = d["center_plot"]
            if (
                d["detection_id"] in owners
                or dist(xy, pos[0]) < 9
                or dist(xy, pos[b]) > min(8, 2 + 0.005 * (times[b] - times[i]))
                or max(d.get("visual_identity_scores", {}).values(), default=0) > 0.5
            ):
                continue
            options.append(d)
        if not options:
            continue
        if any(
            dist(x["center_plot"], y["center_plot"]) > 3.5
            for x, y in combinations(options, 2)
        ):
            return
        if len(options) == 1:
            d = options[0]
            scores = d.get("visual_identity_scores", {})
            if scores.get(uid, 0) > max(
                (v for k, v in scores.items() if k != uid), default=0
            ):
                votes.append(scores[uid])
            track.append((i, d["center_plot"]))
    if (
        len(votes) < 2
        or max(votes) < 0.05
        or len(track) < 15
        or times[track[0][0]] - times[0] > 800
        or times[b] - times[track[-1][0]] > 500
        or dist(track[0][1], pos[b]) < 3
    ):
        return
    # The same ally must stay near the weak centres until they separate.
    guides = [
        u
        for u, team in evidence.teams.items()
        if u != uid
        and team == evidence.teams[uid]
        and all(
            valid_point(rows[i][u].get("position"))
            and dist(rows[i][u]["position"], xy) <= 4.5
            for i, xy in track
        )
        and sum(bool(_observed(rows[i][u])) for i, _ in track) >= len(track) / 2
    ]
    if len(guides) != 1 or not _safe(raw, frames, rows, guides, 0, b):
        return
    track.append((b, pos[b]))
    points = []
    for (i, x), (j, y) in pairwise(track):
        dt = times[j] - times[i]
        if dt > 2100 or dist(x, y) > 1.5 + 0.005 * dt:
            return
        for n in range(i, j):
            if valid_minimap_frame(frames[n]):
                w = (times[n] - times[i]) / dt
                points.append(
                    dict(
                        video_ms=times[n],
                        position=[
                            left + w * (right - left) for left, right in zip(x, y)
                        ],
                    )
                )
    first = points.pop(0)
    if _limit_motion(
        points, (first["video_ms"], first["position"]), (times[b], pos[b])
    ):
        yield dict(
            player_uid=uid,
            start_ms=first["video_ms"],
            end_ms=times[b],
            guide=guides[0],
            reason="unclaimed_opening_track",
            points=[first, *points],
        )


def _excursions(raw, frames, rows, times, ticks, evidence, person):
    uid = person["player_uid"]
    pos = [row[uid].get("position") for row in rows]
    known = [
        i
        for i, xy in enumerate(pos)
        if valid_point(xy) and valid_minimap_frame(frames[i])
    ]
    yield from _prefix(raw, frames, rows, times, ticks, evidence, uid, known, pos)
    jumps = [
        (a, b)
        for a, b in pairwise(known)
        if times[b] - times[a] <= 120 and dist(pos[a], pos[b]) >= 15
    ]
    allies = [
        u
        for u, team in evidence.teams.items()
        if u != uid and team == person["team_uid"]
    ]
    for (a, m), (n, b) in pairwise(jumps):
        start, end = times[a], times[b]
        if not 600 <= end - start <= 5500 or dist(pos[a], pos[b]) > 2 + 0.005 * (
            end - start
        ):
            continue
        inside = [i for i in range(m, n + 1) if valid_minimap_frame(frames[i])]
        if (
            not inside
            or sum(rows[i][uid].get("position_source") == "prior_only" for i in inside)
            < 0.3 * len(inside)
            or any(
                not valid_point(pos[i])
                or min(dist(pos[i], pos[a]), dist(pos[i], pos[b])) < 12
                for i in inside
            )
        ):
            continue
        # A verified POV marker can never be replaced by motion inference.
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for i in inside
            if i in ticks
            for d in ticks[i]["detections"]
        ):
            continue
        left = list(_confirm(ticks, evidence, uid, pos[a], start - 3000, start))
        right = list(_confirm(ticks, evidence, uid, pos[b], end, end + 1600))
        if len(left) < 2 or len(right) < 3:
            continue
        lo, hi = left[-2], right[2]
        if not _safe(raw, frames, rows, [uid], lo, hi):
            continue
        guide, points = _bridge(rows, frames, uid, allies, a, b)
        if not points or guide and not _safe(raw, frames, rows, [guide], lo, hi):
            continue
        # An agent capable of teleporting needs direct competing evidence.
        if teleport_agent(person.get("agent")) and not any(
            m <= i <= n for i in _confirm(ticks, evidence, uid, pos[a], start, end)
        ):
            continue
        yield dict(
            player_uid=uid,
            guide=guide,
            start_ms=start,
            end_ms=end,
            reason="displaced_prior_return",
            points=points,
        )


def proposals(raw, route, source):
    """Return independent estimates on the original grid, without reassigning IDs."""
    # The registry imports this module before it defines the shared validator.
    from .recovery_review import _check_capture

    frames = route["frames"]
    if (
        not frames
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    _check_capture(raw, route, source, frames[0]["round_uid"])
    rows = [{p["player_uid"]: p for p in frame["players"]} for frame in frames]
    times = [f["video_ms"] for f in frames]
    indices = {t: i for i, t in enumerate(times)}
    ticks = {
        indices[o["video_ms"]]: o
        for o in raw["observations"]
        if valid_minimap_frame(o)
        and valid_minimap_frame(frames[indices[o["video_ms"]]])
    }
    evidence = portrait_evidence(raw)
    return [
        window
        for person in route["roster"]
        if person.get("team_uid") and person.get("agent")
        for window in _excursions(raw, frames, rows, times, ticks, evidence, person)
    ]
