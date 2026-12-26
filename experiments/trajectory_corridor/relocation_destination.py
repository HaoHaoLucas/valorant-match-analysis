"""Prefer a visibly arrived portrait to a repeated stale prior after a jump.

A discontinuity is a bound on the change in location, not an ability timestamp.
Only the run already at the destination receives new points. The old track
and the solver's eventual reacquisition remain immutable.
"""

from bisect import bisect_left
from itertools import pairwise
from math import dist
from typing import NamedTuple

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import (
    WindowEvidence,
    protected_player,
)
from src.vod_enrichment.trajectory_route_surface import Surface, load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed
from .physical_paths import _bad
from .recovery_guards import (
    exclusive_guide,
    native_window,
    portrait_evidence,
    relocated_players,
)
from .surface_companion import _identity_vote
from .weak_observation import _fill, _grid


class _Scene(NamedTuple):
    raw: dict
    route: dict
    source: dict
    previous: dict
    rows: list
    times: list
    ticks: dict
    evidence: WindowEvidence
    surface: Surface

    def native(self, i, uid):
        return next(
            (p for p in self.raw["frames"][i]["players"] if p["player_uid"] == uid), {}
        )


def _windows(rows, times, uid):
    for b, row in enumerate(rows):
        p = row[uid]
        if (
            not b
            or p.get("boundary_reason") != "unsupported_prior_reacquisition"
            or not p.get("break_before")
            or not _observed(p)
            or p.get("position_source") not in ("observed", "tracked")
            or p.get("identity_status") != "assigned"
        ):
            continue
        old = rows[b - 1][uid].get("position")
        if not valid_point(old) or dist(old, p["position"]) < 12:
            continue
        a = b
        while a:
            q = rows[a - 1][uid]
            if (
                q.get("method") != "v2_last_or_next_location"
                or q.get("position_source") != "prior_only"
                or q.get("position") != old
                or q.get("observation_ids")
                or q.get("identity_status") != "ambiguous"
                or q.get("break_before")
                or q.get("boundary_reason")
            ):
                break
            a -= 1
        if (
            a
            and 200 <= times[b] - times[a - 1] <= 3500
            and _observed(rows[a - 1][uid])
            and rows[a - 1][uid]["position"] == old
            and all(
                rows[i][uid].get("support_ids") == rows[a - 1][uid]["observation_ids"]
                for i in range(a, b)
            )
        ):
            yield a - 1, b


def _native(p, d):
    return (
        p.get("identity_status") == "assigned"
        and p.get("position_source") == "observed"
        and p.get("observation_ids") == [d["detection_id"]]
        and p.get("position") == d["center_plot"]
    )


def _reading(scene, uid, i, d):
    raw, rows, times, ev = scene.raw, scene.rows, scene.times, scene.evidence
    oid = d["detection_id"]
    return (
        _ordinary(d)
        and ev.allows(times[i], oid, uid)
        and not any(
            oid in p.get("observation_ids", ())
            for p in (*rows[i].values(), *raw["frames"][i]["players"])
            if p["player_uid"] != uid
        )
    )


def _clear_vote(d, uid):
    score = _identity_vote(d, uid)
    return score >= 0.65 and all(
        value <= score - 0.15
        for other, value in d.get("visual_identity_scores", {}).items()
        if other != uid
    )


def _switch(scene, uid, a, b):
    """Bracket the jump with consecutive, mutually exclusive sightings."""
    rows, times, ticks, ev = scene.rows, scene.times, scene.ticks, scene.evidence
    old = rows[a][uid]["position"]
    new = rows[b][uid]["position"]
    origin = []
    landed = []
    team = ev.teams[uid]
    for i in range(bisect_left(times, times[a] - 250), b + 1):
        if times[i] not in ticks:
            continue
        old_hits = []
        new_hits = []
        for d in ticks[times[i]]:
            xy = d.get("center_plot")
            if not valid_point(xy):
                return
            score = _identity_vote(d, uid)
            if not 0.70 <= d.get("detector_score", 0) <= 1:
                continue
            if score >= 0.4 and dist(xy, old) <= 2:
                old_hits.append(d)
            elif score >= 0.65 and dist(xy, new) <= 4:
                new_hits.append(d)
            elif (
                score >= 0.8
                and dist(xy, old) > 5
                and ev.allows(times[i], d["detection_id"], uid)
            ):
                return
        if len(new_hits) > 1 or (landed or new_hits) and old_hits:
            return
        if new_hits:
            d = new_hits[0]
            if not _clear_vote(d, uid) or not _reading(scene, uid, i, d):
                return
            landed.append((i, d))
        elif landed:
            return
        elif old_hits:
            d = max(old_hits, key=lambda value: value["detector_score"])
            if _reading(scene, uid, i, d):
                origin.append((i, d))
    if not origin or len(landed) < 5 or landed[-1][0] != b:
        return
    first = landed[0][0]
    last = origin[-1][0]
    if not (
        a < first
        and 200 <= times[b] - times[first] <= 1500
        and times[first] - times[last] <= 120
        and sum(_identity_vote(d, uid) >= 0.8 for i, d in landed[:-1]) >= 3
    ):
        return
    # Require the same player's independently assigned raw portrait
    # at the prior site, in addition to the last fading origin reading.
    start = None
    for i, d in reversed(origin):
        native = scene.native(i, uid)
        if (
            times[first] - times[i] <= 1500
            and d.get("visual_team_uid") == team
            and _identity_vote(d, uid) >= 0.8
            and _native(native, d)
        ):
            start = i
            break
    if start is None:
        return
    support = [z for z in origin if times[start] - times[z[0]] <= 200]
    if sum(_identity_vote(d, uid) >= 0.75 for _, d in support) < 2 or any(
        times[j] - times[i] > 350 for (i, _), (j, _) in pairwise(support)
    ):
        return
    return support, landed


def _confirmed(scene, uid, b):
    """Follow V2 after the break to an independent color-confirmed owner."""
    rows, times, ev = scene.rows, scene.times, scene.evidence
    anchor = rows[b][uid]["position"]
    seen = []
    colored = False
    for i in range(b, len(rows)):
        p = rows[i][uid]
        if (
            times[i] - times[b] > 400
            or not valid_point(p.get("position"))
            or dist(p["position"], anchor) > 3
            or i > b
            and (p.get("break_before") or p.get("boundary_reason"))
        ):
            return
        if not _observed(p):
            if p.get("method") != "v2_bracket" or p.get("observation_ids"):
                return
            continue
        if (
            len(p["observation_ids"]) != 1
            or p.get("identity_status") != "assigned"
            or p.get("position_source") not in ("observed", "tracked")
        ):
            return
        d = ev.detection(times[i], p["observation_ids"][0])
        if (
            not d
            or not _reading(scene, uid, i, d)
            or d.get("center_plot") != p["position"]
            or not _clear_vote(d, uid)
            or not 0.7 <= d.get("detector_score", 0) <= 1
        ):
            return
        native = scene.native(i, uid)
        if (
            _native(native, d)
            and d.get("visual_team_uid") == ev.teams[uid]
            and _identity_vote(d, uid) >= 0.8
        ):
            colored = True
        seen.append((i, d))
        if len(seen) >= 3 and colored:
            return seen


def _live(f):
    # A top-level replay flag can contradict a stale nested validity record.
    return (
        valid_minimap_frame(f)
        and not f.get("broadcast_replay")
        and f.get("clock_span_kind") in (None, "live")
    )


def _safe(scene, uid, mirrors, a, origin, landed, after):
    raw, route, source, previous = scene.raw, scene.route, scene.source, scene.previous
    rows, times, ev = scene.rows, scene.times, scene.evidence
    evidence_start, first, b, stop = (
        origin[0][0],
        landed[0][0],
        landed[-1][0],
        after[-1][0],
    )
    fs = route["frames"]
    start = min(a, evidence_start)
    if any(
        lo <= times[stop] and hi >= times[start]
        for spans in (
            *source.get("broadcast_replay_intervals_ms", {}).values(),
            raw.get("broadcast_replay_intervals_ms", ()),
        )
        for lo, hi in spans
    ):
        return False
    if any(
        times[start] <= tick["video_ms"] <= times[stop] and not _live(tick)
        for tick in raw["observations"]
    ):
        return False
    if any(
        event["player_uid"] == uid
        and event["dead_from_ms"] <= times[stop]
        and event["dead_through_ms"] >= times[start]
        for event in route.get("death_events", ())
    ):
        return False
    if (
        uid in relocated_players(raw, times[start], times[stop])
        or not _continuous(fs, rows, {uid}, start, stop)
        or not native_window(
            raw,
            rows,
            {uid},
            start,
            stop,
            target=uid,
            output=(times[first], times[b - 1]),
        )
    ):
        return False
    home = rows[b - 1][uid]["position"]
    dest = rows[b][uid]["position"]
    for field in ("accepted", "conflicts"):
        for edit in previous.get(field, ()):
            owner = edit["player_uid"]
            if owner != uid and owner not in mirrors:
                continue
            for pt in edit["points"]:
                if times[start] <= pt["video_ms"] <= times[stop] and (
                    owner == uid
                    or min(dist(pt["position"], home), dist(pt["position"], dest)) < 5
                ):
                    return False
    for i in range(start, stop + 1):
        native = {p["player_uid"]: p for p in raw["frames"][i]["players"]}
        if (
            not _live(fs[i])
            or not _live(raw["frames"][i])
            or i >= evidence_start
            and not exclusive_guide(raw, rows[i], i, uid, ev)
            or rows[i][uid].get("life_state") == "unknown"
            and not rows[i][uid].get("conditional_alive")
        ):
            return False
        for is_route, r in ((True, rows[i]), (False, native)):
            p = r[uid]
            if (
                protected_player(p)
                or p.get("method") == "native_teleport_occluded"
                or p.get("identity_conflict")
                or p.get("rejected_observation_ids")
                or p.get("life_segment_id") != rows[start][uid].get("life_segment_id")
                or p.get("position_region")
                or p.get("camera_gap_estimate")
                or (
                    i > start
                    and not (is_route and i == b)
                    and (p.get("break_before") or p.get("boundary_reason"))
                )
            ):
                return False
            for v in mirrors:
                xy = r[v].get("position")
                if valid_point(xy) and min(dist(xy, home), dist(xy, dest)) < 5:
                    return False
    return True


def _arrival(scene, uid, landed, after):
    """Never interpolate across the discontinuity or alter a measured center."""
    times, surface, ev = scene.times, scene.surface, scene.evidence
    first = landed[0][0]
    b = landed[-1][0]
    originals = dict(landed + after[1:])
    team = ev.teams[uid]
    confirmations = []
    for i in range(first, after[-1][0] + 1):
        native = scene.native(i, uid)
        if (
            native.get("position") is None
            and not native.get("observation_ids")
            and native.get("identity_status") == "unassigned"
        ):
            continue
        if i not in originals or not _native(native, originals[i]):
            return
        if originals[i].get("visual_team_uid") == team:
            confirmations.append(i)
    if not confirmations or times[confirmations[0]] - times[first] > 500:
        return
    if any(times[j] - times[i] > 120 for i, j in pairwise(originals)):
        return
    path = _fill([(i, d["center_plot"], 0) for i, d in landed], times)
    if _bad(surface, times[first : b + 1], [path[i] for i in range(first, b + 1)]):
        return
    points = [dict(video_ms=times[i], position=path[i]) for i in range(first, b)]
    points[0]["break_before"] = True
    return points


def proposals(raw, route, source, *, previous):
    """Return prior-only edits with an explicit break on the first new point."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    fs = route["frames"]
    scene = None
    result = []
    for uid, p in roster.items():
        agent = teleport_agent(p.get("agent"))
        if not agent or not p.get("team_uid"):
            continue
        mirrors = [
            u
            for u, q in roster.items()
            if u != uid and teleport_agent(q.get("agent")) == agent
        ]
        if any(roster[u].get("team_uid") == p["team_uid"] for u in mirrors):
            continue
        for a, b in _windows(rows, times, uid):
            if scene is None:
                surface = load(source, fs)
                if surface is None:
                    return []
                ticks = {t["video_ms"]: t["detections"] for t in obs}
                scene = _Scene(
                    raw,
                    route,
                    source,
                    previous,
                    rows,
                    times,
                    ticks,
                    portrait_evidence(raw),
                    surface,
                )
            evidence = _switch(scene, uid, a, b)
            if not evidence:
                continue
            origin, landed = evidence
            after = _confirmed(scene, uid, b)
            if not after or after[0][1] != landed[-1][1]:
                continue
            first = landed[0][0]
            if not _safe(scene, uid, mirrors, a, origin, landed, after):
                continue
            pts = _arrival(scene, uid, landed, after)
            if not pts:
                continue
            result.append(
                dict(
                    player_uid=uid,
                    reason="visible_jump_arrival",
                    start_ms=times[first],
                    end_ms=times[b - 1],
                    points=pts,
                    discontinuity=dict(
                        last_origin_ms=times[origin[-1][0]],
                        first_destination_ms=times[first],
                        reacquired_ms=times[b],
                    ),
                    evidence=dict(
                        origin_ids=[d["detection_id"] for _, d in origin],
                        arrival_ids=[d["detection_id"] for _, d in landed[:-1]],
                        confirmation_ids=[d["detection_id"] for _, d in after],
                        native_ids=[
                            d["detection_id"]
                            for i, d in origin + landed[:-1] + after
                            if _native(scene.native(i, uid), d)
                        ],
                        colored_ids=[
                            d["detection_id"]
                            for _, d in origin + landed[:-1] + after
                            if d.get("visual_team_uid") == p["team_uid"]
                        ],
                    ),
                )
            )
    return result
