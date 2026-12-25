"""Estimate a long hidden interval from an isolated pair that separates again.

The four visible teammates must remain independently accounted for. Keep
their detections untouched and split the estimate at each missing layout.
"""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _observed
from .physical_paths import _repair, _SPEED
from .portal_return import _owned
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _gaps(rows, times, live, uid):
    for missing, indices in groupby(
        range(len(rows)), lambda i: rows[i][uid]["position"] is None
    ):
        if not missing:
            continue
        gap = list(indices)
        lo, hi = gap[0], gap[-1]
        if not lo or hi + 1 == len(rows) or not 4000 <= times[hi] - times[lo] <= 24000:
            continue
        for visible, run in groupby(gap, live.__getitem__):
            if visible:
                part = list(run)
                if times[part[-1]] - times[part[0]] >= 4000:
                    yield lo, hi
                    break


def _strong(row, t, u, ev):
    if row[u].get("identity_status") != "assigned":
        return False
    d = _owned(row, t, u, ev)
    return bool(d and d["detector_score"] >= 0.4 and _identity_vote(d, u) >= 0.6)


def _anchor(rows, times, live, uid, ally, start, step, ev):
    """Two distinct simultaneous readings establish the pair at either end."""
    found = None
    for i in range(start + step, len(times) if step > 0 else -1, step):
        if abs(times[i] - times[start]) > 6000 or not live[i]:
            return
        p = rows[i][uid]
        if p.get("position_source") == "prior_only" or p.get("method") in (
            "v2_visible_team_group",
            "v2_bracket",
        ):
            continue
        if (
            not _observed(p)
            or not valid_point(rows[i][ally]["position"])
            or dist(p["position"], rows[i][ally]["position"]) > 4
        ):
            return
        if not _strong(rows[i], times[i], uid, ev) or not _strong(
            rows[i], times[i], ally, ev
        ):
            continue
        if found is not None:
            if abs(times[found] - times[i]) <= 500:
                return i
            return
        found = i


def _visible_team(rows, times, visible, allies, guide, ev):
    if any(not valid_point(rows[i][guide]["position"]) for i in visible):
        return False
    for q in allies:
        seen = []
        for i in visible:
            p = rows[i][q]
            if not valid_point(p["position"]) or p.get("boundary_reason"):
                return False
            if q != guide and dist(p["position"], rows[i][guide]["position"]) < 4:
                return False
            if _strong(rows[i], times[i], q, ev):
                seen.append(i)
        if len(seen) < 12 or any(
            times[j] - times[i] > (750 if q == guide else 500)
            for i, j in pairwise([visible[0], *seen, visible[-1]])
        ):
            return False
        if any(
            dist(rows[i][q]["position"], rows[j][q]["position"])
            > 0.8 + _SPEED * (times[j] - times[i])
            for i, j in pairwise(visible)
        ):
            return False
    return True


def _segments(raw, fs, rows, times, live, actors, uid, a, b):
    """Allow only brief synchronized layout losses, never an unseen replay."""
    if relocated_players(raw, times[a], times[b]) & actors:
        return
    segments = []
    for visible, run in groupby(range(a, b + 1), live.__getitem__):
        part = list(run)
        x, y = part[0], part[-1]
        if visible:
            if not native_window(
                raw, rows, actors, x, y, target=uid, output=(times[x], times[y])
            ):
                return
            segments.append(part)
        elif (
            len(part) > 2
            or times[y + 1] - times[x - 1] > 120
            # A camera change can also flag the second invalid frame as
            # a cut. Only tolerate a layout dropout confirmed by both
            # streams. No points or path edges are emitted across it.
            or not any(
                all(
                    frame.get("validity", {}).get("layout_valid") is False
                    for frame in (fs[i], raw["frames"][i])
                )
                for i in part
            )
        ):
            return
    if len(segments) > 3:
        return
    life = {}
    for i in range(a, b + 1):
        nf = raw["frames"][i]
        if (
            nonlive_frame(nf)
            or nonlive_frame(fs[i])
            or live[i] != valid_minimap_frame(nf)
            or nf.get("cut")
            or fs[i].get("cut")
            or bool(nf.get("validity", {}).get("cut"))
            != bool(fs[i].get("validity", {}).get("cut"))
            or (i > a and times[i] - times[i - 1] > 120)
        ):
            return
        native = {p["player_uid"]: p for p in nf["players"]}
        if len(native) != len(nf["players"]) or native.keys() != rows[i].keys():
            return
        for q in actors:
            for stream, p in enumerate((rows[i][q], native[q])):
                segment = p.get("life_segment_id")
                if (
                    segment is not None
                    and life.setdefault((stream, q), segment) != segment
                ):
                    return
                if (
                    protected_player(p)
                    or p.get("method") == "native_teleport_occluded"
                    or p.get("life_state")
                    not in (("alive",) if live[i] else ("alive", "unknown"))
                ):
                    return
            if (
                live[i]
                and i > a
                and live[i - 1]
                and q != uid
                and rows[i][q].get("break_before")
            ):
                return
    return segments


def _supported(raw, rows, times, ticks, uid, guide, a, b, lo, hi, ev):
    # The target must have joined the guide's visible group before its
    # location expired. An alternative portrait invalidates the estimate.
    shared = 0
    for i in range(a, b + 1):
        p = rows[i][uid]
        if p.get("boundary_reason"):
            return False
        if p.get("method") == "v2_visible_team_group":
            if (
                not valid_point(p.get("position"))
                or dist(p["position"], rows[i][guide]["position"]) > 1.5
            ):
                return False
            ids = p.get("observation_ids", ())
            if ids:
                if (
                    len(ids) != 1
                    or ids != rows[i][guide].get("observation_ids")
                    or not _observed(rows[i][guide])
                    or not all(ev.allows(times[i], ids[0], q) for q in (uid, guide))
                ):
                    return False
                if i < lo:
                    shared += 1
        tick = ticks.get(times[i])
        if tick and (
            nonlive_frame(tick)
            or (
                (tick.get("cut") or tick.get("validity", {}).get("cut"))
                and not raw["frames"][i].get("validity", {}).get("cut")
            )
        ):
            return False
        if not lo <= i <= hi:
            continue
        native = next(p for p in raw["frames"][i]["players"] if p["player_uid"] == uid)
        if native.get("position") is not None or any(
            q.get("observation_ids") or q.get("identity_status") == "assigned"
            for q in (p, native)
        ):
            return False
        for d in (tick or {}).get("detections", ()):
            if (
                d.get("named_pov_evidence", {}).get("player_uid") == uid
                or _identity_vote(d, uid) >= 0.4
            ):
                return False
    return shared >= 3


def _estimate(surface, rows, times, segments, uid, guide, lo, hi):
    # Fade only the two endpoint offsets. Estimate each visible stretch
    # separately and never move a retained position to make a path fit.
    left, right = lo - 1, hi + 1

    def xy(i):
        pos = rows[i][guide]["position"]
        if i in (left, right):
            return rows[i][uid]["position"]
        for end in (left, right):
            w = 1 - abs(times[end] - times[i]) / 1500
            if w > 0:
                return [
                    x + w * (y - z)
                    for x, y, z in zip(
                        pos, rows[end][uid]["position"], rows[end][guide]["position"]
                    )
                ]
        return pos

    points = []
    for part in segments:
        indices = [i for i in part if left <= i <= right]
        if not indices:
            continue
        if len(indices) < 2:
            return
        path = [xy(i) for i in indices]
        # Even valid endpoints can displace an intermediate point off-map.
        if not all(map(valid_point, path)):
            return
        repaired = _repair(surface, [times[i] for i in indices], path)
        if not repaired:
            return
        for i, position in zip(indices, repaired[0]):
            if dist(position, rows[i][guide]["position"]) > 3.5:
                return
            if lo <= i <= hi:
                point = dict(video_ms=times[i], position=position)
                if i == part[0]:
                    point["break_before"] = True
                points.append(point)
    return points


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    fs = route["frames"]
    live = list(map(valid_minimap_frame, fs))
    ev = None
    out = []
    for uid, person in roster.items():
        if (
            not person.get("team_uid")
            or not person.get("agent")
            or teleport_agent(person.get("agent"))
        ):
            continue
        allies = {
            q
            for q, r in roster.items()
            if q != uid and r.get("team_uid") == person["team_uid"]
        }
        if len(allies) != 4 or any(
            (roster[q].get("agent") or "").casefold() == person["agent"].casefold()
            for q in allies
        ):
            continue
        for lo, hi in _gaps(rows, times, live, uid):
            if ev is None:
                ev = portrait_evidence(raw)
                ticks = {t["video_ms"]: t for t in obs}
                surface = load(source, fs)
                if surface is None:
                    return []
            candidates = []
            for guide in allies:
                a = _anchor(rows, times, live, uid, guide, lo, -1, ev)
                b = _anchor(rows, times, live, uid, guide, hi, 1, ev)
                if a is not None and b is not None:
                    candidates.append((a, b, guide))
            if len(candidates) != 1:
                continue
            a, b, guide = candidates[0]
            if not all(valid_point(rows[i][uid]["position"]) for i in (lo - 1, hi + 1)):
                continue
            parts = _segments(raw, fs, rows, times, live, allies | {uid}, uid, a, b)
            if not parts:
                continue
            visible = [i for part in parts for i in part]
            if not _visible_team(
                rows, times, visible, allies, guide, ev
            ) or not _supported(raw, rows, times, ticks, uid, guide, a, b, lo, hi, ev):
                continue
            points = _estimate(surface, rows, times, parts, uid, guide, lo, hi)
            if points:
                out.append(
                    dict(
                        player_uid=uid,
                        guide=guide,
                        reason="sustained_pair_overlap",
                        start_ms=times[a],
                        end_ms=times[b],
                        points=points,
                    )
                )
    return out
