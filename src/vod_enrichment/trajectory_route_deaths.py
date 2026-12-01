"""Bind newly visible broadcast death crosses to named life transitions."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math

import cv2
import numpy as np

from . import trajectory_route_appearance as visual
from . import trajectory_route_death_transitions as transitions
from .trajectory_route_death_transitions import _crosses
from .trajectory_routes import MAX_NATIVE_GAP, SPEED, _estimate

_LAST_SEEN_MS = 1100


def _last_seen(frames, states, start):
    end = frames[start]["video_ms"]
    segment = None
    terminal = None
    for i in range(start - 1, -1, -1):
        t = frames[i]["video_ms"]
        state = states[i]
        current_segment = state.get("life_segment_id")
        valid = visual.valid(frames[i])
        flags = frames[i].get("validity", {})
        # A registered cut may separate a dubious terminal track from a
        # recent named observation in the same plot coordinates.
        registered_cut = (
            terminal is not None
            and flags.get("cut")
            and flags.get("layout_valid") is True
            and flags.get("registration_valid") is True
            and visual.valid({
                **frames[i], "view_valid": True, "validity": {**flags, "cut": False}
            })
        )
        if (
            end - t > _LAST_SEEN_MS
            or frames[i + 1]["video_ms"] - t > 300
            or not (valid or registered_cut)
            or state["life_state"] == "dead"
            or (
                i + 1 < start
                and (
                    states[i + 1].get("verified_displacement")
                    or states[i + 1].get("verified_life_return")
                    or states[i + 1].get("boundary_reason")
                    or (terminal is None and states[i + 1].get("break_before"))
                )
            )
            or (segment and current_segment and current_segment != segment)
        ):
            break
        # The HUD can lose the life ID briefly as the portrait disappears.
        # Keep the nearest known life on this side of any explicit boundary.
        segment = current_segment or segment
        if (
            valid
            and state.get("identity_status") == "assigned"
            and state.get("position") is not None
            and state.get("position_source") in ("observed", "tracked")
        ):
            reading = dict(
                video_ms=t, position=state["position"], source=state["position_source"]
            )
            named_alive = state["life_state"] == "alive" and visual.named_root(state)
            if terminal is None:
                if named_alive or not state.get("method", "").startswith("v2_"):
                    return reading
                terminal = reading
            elif named_alive:
                elapsed = terminal["video_ms"] - t
                # Reject the terminal track only when normal motion between
                # its endpoint and the independent named observation is impossible.
                if math.dist(terminal["position"], reading["position"]) > 1.5 + SPEED * elapsed:
                    return reading
                break
    return terminal


def _hud_boundary(frames, hud_states, times, start, stop):
    """Bracket a sustained death even if the animated HUD briefly reads unknown."""
    # Named killfeed clipping replaces life_state with dead. Inspect the saved
    # pre-feed state so that a banner cannot independently confirm itself.
    start = next((i for i in range(start, stop) if hud_states[i] == "dead"), stop)
    if start == stop:
        return None
    confirmed = bisect_left(times, times[start] + 200, start, stop)
    if confirmed == stop or any(v != "dead" for v in hud_states[start : confirmed + 1]):
        return None
    previous = start - 1
    while previous >= 0 and hud_states[previous] == "unknown":
        if times[start] - times[previous] > 500:
            return None
        previous -= 1
    if (
        previous < 0
        or hud_states[previous] != "alive"
        or times[start] - times[previous] > 500
    ):
        return None
    for k in range(previous, confirmed + 1):
        if not visual.valid(frames[k]) or (
            k > previous and times[k] - times[k - 1] > 300
        ):
            return None
    return dict(
        last_alive_ms=times[previous],
        first_dead_ms=times[start],
        confirmed_ms=times[confirmed],
    )


def _episodes(routes, life):
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    feed = {(e["player_uid"], e["video_ms"]): e for e in life.get("events", [])}
    timelines = defaultdict(list)
    for frame in frames:
        for state in frame["players"]:
            timelines[state["player_uid"]].append(state)
    events = []
    for uid, states in timelines.items():
        hud_states = [
            s.get("life_before_feed", "unknown")
            if s.get("life_source") == "named_opponent_killfeed"
            else s["life_state"]
            for s in states
        ]
        i = 0
        life_start = 0
        while i < len(states):
            if states[i]["life_state"] != "dead":
                i += 1
                continue
            start = i
            while i < len(states) and states[i]["life_state"] == "dead":
                i += 1
            search_from_ms = times[life_start]
            life_start = i
            banner = next(
                (
                    feed[uid, s["killfeed_video_ms"]]
                    for s in states[start:i]
                    if (uid, s.get("killfeed_video_ms")) in feed
                ),
                None,
            )
            hud = _hud_boundary(frames, hud_states, times, start, i)
            if not banner and not hud:
                continue
            use_hud = hud is not None and (
                not banner or hud["first_dead_ms"] < banner["video_ms"] - 1
            )
            t = hud["first_dead_ms"] if use_hud else banner["video_ms"]
            # An existing HUD boundary and a later banner can refer to the same dead interval.
            event = dict(
                player_uid=uid,
                round_uid=frames[start]["round_uid"],
                video_ms=t,
                time_source="hud_life_transition"
                if use_hud
                else "named_opponent_killfeed",
                identity_source="named_opponent_killfeed"
                if banner
                else "roster_hud_slot",
                killfeed_first_ms=banner["video_ms"] if banner else None,
                hud_boundary=hud,
                search_from_ms=search_from_ms,
                dead_from_ms=times[start],
                dead_through_ms=times[i - 1],
                last_seen=_last_seen(frames, states, start),
                position=None,
                location_source="unknown",
                marker=None,
            )
            if banner and banner.get("banner_onset"):
                event["killfeed_first_named_ms"] = banner["banner_onset"]["first_named_ms"]
            event["confirmed_ms"] = (
                hud["confirmed_ms"]
                if use_hud
                else banner["readings"][1]["video_ms"]
                if banner and len(banner.get("readings", [])) >= 2
                else times[min(i - 1, bisect_left(times, times[start] + 200))]
            )
            event["victim_color"] = (
                banner["readings"][0].get("color")
                if banner and banner.get("readings")
                else None
            )
            events.append(event)
    return sorted(events, key=lambda e: (e["video_ms"], e["player_uid"]))


_OFFSETS = (-950, -650, -400, -300, -200, -100, 0, 100, 200, 300, 400, 650, 900)


def _samples(event, frames, times):
    t = event["video_ms"]
    anchor = min(
        range(
            max(0, bisect_left(times, t) - 1),
            min(len(times), bisect_left(times, t) + 1),
        ),
        key=lambda j: abs(times[j] - t),
    )
    if not visual.valid(frames[anchor]):
        return []
    points = []
    for offset in _OFFSETS:
        i = bisect_left(times, t + offset)
        if (
            i >= len(times)
            or not event["search_from_ms"] <= times[i] <= event["dead_through_ms"]
            or abs(times[i] - t - offset) > 65
        ):
            continue
        lo, hi = sorted((i, anchor))
        if all(
            visual.valid(frames[k]) and (k == lo or times[k] - times[k - 1] <= 300)
            for k in range(lo, hi + 1)
        ):
            points.append(times[i])
    return sorted(set(points))


def _new_markers(event, times, readings, registration, diameter):
    t = event["video_ms"]
    prior = [s for s in times if s <= t - 500]
    if len(prior) < 2:
        return []
    radius = max(2, 0.16 * diameter)
    winners = []
    for s in times:
        if not -480 <= s - t <= 420:
            continue
        for color, x, y, score in readings.get(s, ()):
            if event["victim_color"] and color != event["victim_color"]:
                continue

            def nearby(ms):
                return next(
                    (
                        p
                        for p in readings.get(ms, ())
                        if p[0] == color and math.hypot(p[1] - x, p[2] - y) <= radius
                    ),
                    None,
                )

            if any(nearby(before) for before in prior):
                continue
            witnesses = [ms for ms in times if ms >= s and nearby(ms)]
            if len(witnesses) < 2 or witnesses[-1] - s < 150:
                continue
            if any(
                m["color"] == color and math.dist(m["center_px"], (x, y)) <= radius
                for m in winners
            ):
                continue
            dx, dy = registration["rect"][:2]
            pos = visual.project(registration["homography"], (dx + x, dy + y))
            if all(0 <= v <= 100 for v in pos):
                winners.append(
                    dict(
                        color=color,
                        center_px=[x, y],
                        position=list(pos),
                        first_seen_ms=s,
                        confirmed_ms=next(ms for ms in witnesses if ms - s >= 150),
                        last_absent_ms=max(
                            ms for ms in times if ms < s and not nearby(ms)
                        ),
                        shape_score=round(score, 3),
                    )
                )
    return winners


def _bind(events, candidates, diameter, teams, registration):
    claims = []
    for event, markers in zip(events, candidates):
        seen = event["last_seen"]
        if not seen:
            # Timing and team color cannot identify a cross elsewhere on the map.
            # Keep the candidates available for independently witnessed overlap.
            claims.append([])
            continue
        event.update(position=seen["position"], location_source="last_seen_estimate")
        plausible = []
        if markers:
            inv = np.linalg.inv(registration["homography"])
            sx, sy = visual.project(inv, seen["position"])
            center = (sx - registration["rect"][0], sy - registration["rect"][1])
            for marker in markers:
                elapsed = abs(marker["first_seen_ms"] - seen["video_ms"])
                # A nearby living portrait can also match the coloured X template.
                if (
                    math.dist(center, marker["center_px"]) <= diameter * 0.65
                    and math.dist(seen["position"], marker["position"])
                    <= 1.5 + SPEED * elapsed
                ):
                    plausible.append(marker)
        claims.append(plausible)
    for i, (event, options) in enumerate(zip(events, claims)):
        if len(options) != 1:
            continue
        marker = options[0]
        owners = []
        for j, other in enumerate(events):
            if abs(other["video_ms"] - event["video_ms"]) > 1000:
                continue
            if any(
                m["color"] == marker["color"]
                and math.dist(m["center_px"], marker["center_px"]) <= diameter * 0.35
                for m in claims[j]
            ):
                owners.append(j)
        if len(owners) > 1:
            # A lone body cross cannot distinguish two simultaneous nearby victims.
            # Share a region only when both recent named positions independently support it.
            if not all(
                teams[events[j]["player_uid"]] == teams[event["player_uid"]]
                and len(claims[j]) == 1
                and events[j]["last_seen"]
                and math.dist(events[j]["last_seen"]["position"], marker["position"])
                <= 3
                for j in owners
            ):
                continue
            event["shared_with"] = [events[j]["player_uid"] for j in owners if i != j]
            source = "shared_death_area"
        else:
            source = "observed_death_marker"
        event.update(position=marker["position"], location_source=source, marker=marker)


def _occluded_area(event, markers, routes, times, teams, reg, diameter):
    """Keep a measured region when an unresolved victim overlaps a known teammate."""
    if (
        event["location_source"] != "unknown"
        or not event.get("victim_color")
        or len(markers) < 2
    ):
        return
    uid = event["player_uid"]
    inverse = np.linalg.inv(reg["homography"])
    origin = reg["rect"][:2]

    def pixels(position):
        return np.subtract(visual.project(inverse, position), origin)

    stop = bisect_left(times, event["dead_from_ms"])
    for k in range(stop - 1, -1, -1):
        frame = routes["frames"][k]
        if event["dead_from_ms"] - times[k] > 650 or not visual.valid(frame):
            break
        states = {p["player_uid"]: p for p in frame["players"]}
        victim = states[uid]
        if victim["life_state"] == "dead":
            break
        if (
            victim.get("position") is None
            or victim.get("identity_status") != "ambiguous"
        ):
            continue
        center = pixels(victim["position"])
        peers = [
            p
            for peer in victim.get("identity_candidates") or []
            if peer != uid
            and peer in states
            and teams[peer] == teams[uid]
            and (p := states[peer]).get("identity_status") == "assigned"
            and p.get("life_state") != "dead"
            and p.get("position") is not None
            and p.get("position_source") in ("tracked", "observed")
            and math.dist(pixels(p["position"]), center) <= diameter
        ]
        if not peers:
            continue
        nearby = [
            m
            for m in markers
            if m["color"] == event["victim_color"]
            and math.dist(center, m["center_px"]) <= diameter * 1.25
            and any(
                math.dist(pixels(p["position"]), m["center_px"]) <= diameter * 1.25
                for p in peers
            )
        ]
        if not nearby or (
            len(nearby) == 1 and math.dist(center, nearby[0]["center_px"]) > diameter
        ):
            continue
        position = np.mean([m["position"] for m in nearby], axis=0).tolist()
        event.update(
            location_source="occluded_marker_area",
            position=position,
            area_markers=nearby,
            nearby_players=sorted(p["player_uid"] for p in peers),
            overlap_witness_ms=times[k],
        )
        px, py = reg["rect"][:2]
        limits = [
            visual.project(
                reg["homography"],
                (px + m["center_px"][0] + dx, py + m["center_px"][1] + dy),
            )
            for m in nearby
            for dx, dy in (
                (diameter / 2, 0),
                (-diameter / 2, 0),
                (0, diameter / 2),
                (0, -diameter / 2),
            )
        ]
        event["estimate_radius_percent"] = max(
            math.dist(position, point) for point in limits
        )
        return


def _revealed_cross(event, events, teams, frames, times, source):
    """Confirm a faint early cross when nearby players later uncover its shape."""
    seen = event["last_seen"]
    if (
        event["location_source"] != "last_seen_estimate"
        or not seen
        or not event.get("victim_color")
    ):
        return
    reg = source["registration"]
    dia = source["avatar_diameter_px"]
    rect = reg["rect"]
    origin = rect[:2]
    t = event["video_ms"]
    center = np.subtract(
        visual.project(np.linalg.inv(reg["homography"]), seen["position"]), origin
    )
    next_death = min(
        (
            e["video_ms"]
            for e in events
            if e is not event
            and e["video_ms"] >= t
            and teams[e["player_uid"]] == teams[event["player_uid"]]
        ),
        default=math.inf,
    )
    timeset = []
    last = None
    for offset in range(-800, 5501, 150):
        i = bisect_left(times, t + offset)
        if (
            i == len(times)
            or times[i] > event["dead_through_ms"]
            or times[i] >= next_death
        ):
            break
        if times[i] < event["search_from_ms"]:
            continue
        if last is not None and (
            times[i] - times[last] > 250
            or any(not visual.valid(f) for f in frames[last + 1 : i + 1])
        ):
            if times[i] > t:
                break
            timeset.clear()
        if visual.valid(frames[i]):
            timeset.append(times[i])
        last = i
    if len(timeset) < 8 or timeset[-1] - t < 1200:
        return
    x, y = np.rint(center).astype(int)
    r = round(dia * 2)
    x0, y0 = max(0, x - r), max(0, y - r)
    hits = []
    for ms, roi in visual._crops_at(source["media_path"], rect, timeset):
        local = roi[
            y0 : min(roi.shape[0], y + r + 1), x0 : min(roi.shape[1], x + r + 1)
        ]
        if min(local.shape[:2]) < dia:
            continue
        for color, u, v, score in _crosses(local, dia):
            point = [x0 + u, y0 + v]
            if color == event["victim_color"] and math.dist(point, center) <= dia:
                hits.append((ms, point, score))
    if sum(ms < t - 400 for ms in timeset) < 2:
        return
    candidates = []
    for early, point, _ in hits:
        if not -400 <= early - t <= 1100:
            continue
        radius = dia * 0.19
        if any(ms < t - 400 and math.dist(xy, point) <= radius for ms, xy, _ in hits):
            continue
        stable = [
            (ms, xy, sc)
            for ms, xy, sc in hits
            if ms >= max(early, t + 1200)
            and sc >= 0.65
            and math.dist(xy, point) <= radius
        ]
        if len(stable) < 3 or stable[-1][0] - stable[0][0] < 300:
            continue
        if any(math.dist(point, p["center_px"]) <= radius for p in candidates):
            continue
        xy = np.median([p for _, p, _ in stable], axis=0).tolist()
        pos = list(visual.project(reg["homography"], np.add(xy, origin)))
        if not all(0 <= u <= 100 for u in pos):
            continue
        candidates.append(
            dict(
                color=event["victim_color"],
                center_px=xy,
                position=pos,
                first_seen_ms=early,
                confirmed_ms=stable[-1][0],
                late_witness_ms=[ms for ms, _, _ in stable],
                last_absent_ms=max(ms for ms in timeset if ms < early),
                shape_score=round(float(np.median([sc for _, _, sc in stable])), 3),
            )
        )
    if len(candidates) == 1:
        marker = candidates[0]
        event.update(
            marker=marker,
            position=marker["position"],
            location_source="observed_death_marker",
        )


def _terminal_candidates(frames, times, event):
    """Find weak positions between this player's last measured track and death."""
    uid = event["player_uid"]
    stop = bisect_left(times, event["dead_from_ms"])
    first = bisect_left(
        times, max(event["search_from_ms"], event["dead_from_ms"] - _LAST_SEEN_MS)
    )
    if stop >= len(frames) or not visual.valid(frames[stop]):
        return None
    cut = (event.get("transition") or {}).get("shot_boundary_ms")
    pending = []
    segment = None
    for k in range(stop - 1, first - 1, -1):
        f = frames[k]
        t = times[k]
        p = next(s for s in f["players"] if s["player_uid"] == uid)
        life = p.get("life_segment_id")
        if (
            f["round_uid"] != event["round_uid"]
            or times[k + 1] - t > MAX_NATIVE_GAP
            or p["life_state"] == "dead"
            or (segment is not None and life is not None and segment != life)
            or p.get("verified_displacement")
            or p.get("camera_gap_estimate")
        ):
            return None
        if life is not None:
            segment = life
        if not visual.valid(f):
            flags = f.get("validity", {})
            # Only the transition reader can attest to unchanged local map
            # registration across a shot. Never draw on the cut frames.
            if not (
                cut
                and cut[0] < t < cut[1]
                and flags.get("cut")
                and flags.get("registration_valid") is True
                and flags.get("layout_valid") is True
            ):
                return None
            continue
        source = p.get("position_source")
        identities = p.get("identity_candidates")
        if identities and uid not in identities:
            return None
        one_sided = (
            source == "tracked"
            and p.get("method") == "one_sided_native_flow"
            and p["identity_status"] == "ambiguous"
        )
        if source in ("observed", "tracked", "group_shared") and not one_sided:
            if (
                source == "group_shared"
                or p["identity_status"] != "assigned"
                or p["position"] is None
            ):
                return None
            seen = dict(video_ms=t, position=p["position"], source=source)
            return seen, list(reversed(pending))
        if p.get("break_before"):
            # A lost HUD life ID or an empty position also splits the renderer.
            # An explicit movement/life boundary cannot serve as a waypoint.
            prev = (
                next(
                    (s for s in frames[k - 1]["players"] if s["player_uid"] == uid),
                    None,
                )
                if k
                else None
            )
            if not (
                p["life_state"] == "unknown"
                and life is None
                and prev
                and (p["position"] is None or prev["position"] is None)
            ):
                return None
        pending.append((t, p))
    return None


def _select_death_path(seen, tail, end, arrival, radius, surface):
    """Keep a feasible route, or reconstruct its weak suffix from reachable waypoints."""
    start, origin = seen["video_ms"], seen["position"]
    span = max(0.0, arrival - start)
    distance = math.dist(origin, end)
    if distance > radius + SPEED * span:
        return None

    def compatible(t, state):
        xy = state["position"]
        return (
            xy is not None
            and math.dist(origin, xy) <= radius + SPEED * (t - start)
            and math.dist(xy, end) <= radius + SPEED * max(0.0, arrival - t)
        )

    if all(compatible(t, p) for t, p in tail):
        return None

    # Keep corroborated optical flow and its original uncertain attribution.
    # Only the weak suffix after that point is eligible for a new estimate.
    supports = [seen]
    for index in range(len(tail) - 1, -1, -1):
        t, state = tail[index]
        if state["position_source"] == "tracked" and compatible(t, state):
            start, origin = t, state["position"]
            supports.append(
                dict(
                    video_ms=t,
                    position=origin,
                    source="tracked",
                    identity_status=state["identity_status"],
                    method=state["method"],
                )
            )
            tail = tail[index + 1 :]
            span = max(0.0, arrival - start)
            distance = math.dist(origin, end)
            if all(compatible(t, p) for t, p in tail):
                return None
            break

    # A measured icon occupies a region. Keep a corroborated living center
    # inside it, otherwise approach the cross without exceeding the speed bound.
    fraction = 0.0 if distance <= radius else min(1.0, SPEED * span / distance)
    target = [a + fraction * (b - a) for a, b in zip(origin, end)]
    knots = [(start, origin)]
    for t, p in tail:
        xy = p["position"]
        prev_t, prev_xy = knots[-1]
        if (
            t < arrival
            and xy is not None
            and math.dist(prev_xy, xy) <= SPEED * (t - prev_t)
            and math.dist(xy, target) <= SPEED * (arrival - t)
        ):
            knots.append((t, xy))
    if arrival > start:
        knots.append((arrival, target))
    if surface is not None:
        if surface.distance_at(origin) > 0.75:
            return None
        for (_, a), (_, b) in zip(knots, knots[1:]):
            for xy in np.linspace(a, b, max(2, math.ceil(math.dist(a, b) * 2) + 1)):
                if surface.distance_at(xy) > 0.75:
                    return None
    ts, xys = zip(*knots)
    x, y = zip(*xys)
    at = [t for t, _ in tail]
    points = np.column_stack((np.interp(at, ts, x), np.interp(at, ts, y))).tolist()
    return tail, points, supports


def _anchor(routes, times, event, surface):
    if event["location_source"] not in (
        "observed_death_marker",
        "observed_portrait_transition",
    ):
        return 0
    candidates = _terminal_candidates(routes["frames"], times, event)
    if candidates is None:
        return 0
    seen, tail = candidates
    transition = event.get("transition")
    measured_ms = (
        transition["before_ms"] if transition else event["marker"]["first_seen_ms"]
    )
    radius = event["marker_radius_percent"]
    arrival = min(event["dead_from_ms"], measured_ms)
    selection = _select_death_path(
        seen, tail, event["position"], arrival, radius, surface
    )
    if selection is None:
        return 0
    tail, points, support = selection
    start = support[-1]["video_ms"]
    support.append(
        dict(
            video_ms=measured_ms,
            position=event["position"],
            source="observed_portrait_transition" if transition else "death_marker",
            player_uid=event["player_uid"],
        )
    )
    for (t, p), point in zip(tail, points, strict=True):
        identity = p["identity_status"]
        uncertainty = radius + SPEED * min(t - start, max(0.0, arrival - t))
        _estimate(
            p,
            point,
            "interpolated",
            "death_marker_bridge",
            uncertainty,
            support,
        )
        # Estimating a coordinate supplies no further identity evidence.
        p["identity_status"] = identity
    return len(points)


def _survivor(routes, event, times, teams):
    """Resolve an explicit two-person track only when the departing portrait is named again."""
    if event["location_source"] != "observed_death_marker":
        return 0
    frames = routes["frames"]
    victim = event["player_uid"]
    start = bisect_left(times, max(event["dead_from_ms"], event["video_ms"]))
    if start == len(times):
        return 0
    end = bisect_right(times, min(event["dead_through_ms"], times[start] + 1200))
    # Keep named observations and group measurements immutable. A route estimate
    # cannot witness its own identity. Require an independent subsequent portrait.
    future = {}
    resolved = 0
    for k in range(end - 1, start - 1, -1):
        if not visual.valid(frames[k]) or (
            k + 1 < end and times[k + 1] - times[k] > 300
        ):
            future.clear()
        if not visual.valid(frames[k]):
            continue
        for p in frames[k]["players"]:
            uid = p["player_uid"]
            if uid == victim or teams[uid] != teams[victim]:
                continue
            if p["life_state"] == "dead" or p.get("position") is None:
                future.pop(uid, None)
                continue
            if visual.named_root(p):
                future[uid] = (k, p)
            elif (
                p["identity_status"] == "ambiguous"
                and p.get("position_source") == "tracked"
                and set(p.get("identity_candidates") or []) == {uid, victim}
                and uid in future
            ):
                j, named = future[uid]
                dt = times[j] - times[k]
                # A track resting on the cross can be the death graphic itself.
                if (
                    0 < dt <= 650
                    and p.get("life_segment_id") == named.get("life_segment_id")
                    and math.dist(p["position"], event["position"])
                    > event["marker_radius_percent"]
                    and math.dist(p["position"], event["position"])
                    <= 2 + SPEED * (times[k] - times[start])
                    and math.dist(p["position"], named["position"]) <= SPEED * dt
                ):
                    p["death_identity_support"] = dict(
                        victim_uid=victim,
                        death_ms=event["video_ms"],
                        original_candidates=p["identity_candidates"],
                        named_video_ms=times[j],
                        observation_ids=named["observation_ids"],
                    )
                    p.update(identity_status="assigned", identity_candidates=[])
                    resolved += 1
            if p.get("break_before") or p.get("verified_displacement"):
                future.pop(uid, None)
    return resolved


def _withhold_opposing_marker_overlap(events, teams, registration, diameter):
    """A last-seen estimate cannot inherit an independently attributed corpse."""
    inverse = np.linalg.inv(registration["homography"])
    origin = registration["rect"][:2]
    marked = [e for e in events if e["location_source"] == "observed_death_marker"]
    for event in events:
        if event["location_source"] != "last_seen_estimate":
            continue
        seen = event["last_seen"]
        center = np.subtract(visual.project(inverse, seen["position"]), origin)
        for other in marked:
            marker = other["marker"]
            if (
                teams[event["player_uid"]] != teams[other["player_uid"]]
                and other["video_ms"] <= seen["video_ms"]
                and marker["first_seen_ms"] <= event["video_ms"]
                and abs(marker["first_seen_ms"] - seen["video_ms"]) <= MAX_NATIVE_GAP
                and math.dist(center, marker["center_px"]) <= diameter / 2
            ):
                event.update(
                    position=None,
                    location_source="unknown",
                    opposing_marker_overlap=dict(
                        player_uid=other["player_uid"],
                        first_seen_ms=marker["first_seen_ms"],
                        center_px=marker["center_px"],
                    ),
                )
                break


def _native_marker_witness(event, marker, observations, snapshots, team, diameter):
    """Verify a named portrait immediately before a new cross in the same pixels."""
    uid = event["player_uid"]
    onset = marker["first_seen_ms"]
    start = max(event["search_from_ms"], onset - 700)
    recent = [
        o for o in observations
        if start <= o["video_ms"] <= marker["confirmed_ms"]
    ]
    if not recent or any(
        o["round_uid"] != event["round_uid"] or not o["view_valid"] or o.get("cut")
        or o["video_ms"] not in snapshots
        for o in recent
    ):
        return None
    if any(b["video_ms"] - a["video_ms"] > 150 for a, b in zip(recent, recent[1:])):
        return None
    witnesses = []
    absent = []
    for obs in recent:
        t = obs["video_ms"]
        nearby = [
            d for d in obs["detections"]
            if math.dist(d["center_px"], marker["center_px"]) <= diameter / 2
        ]
        if not nearby:
            absent.append(t)
            continue
        if absent:
            witnesses.clear()
            absent.clear()
        if t >= min(onset, event["dead_from_ms"]) or len(nearby) != 1:
            witnesses.clear()
            continue
        (detection,) = nearby
        scores = detection.get("visual_identity_scores", {})
        score = scores.get(uid, 0)
        rival = max((value for player, value in scores.items() if player != uid), default=0)
        if (
            detection.get("visual_team_uid") != team
            or detection.get("detector_score", 0) < 0.8
            or score < 0.22
            or score <= rival
        ):
            witnesses.clear()
            continue
        witnesses.append(dict(
            video_ms=t, observation_id=detection["detection_id"],
            visual_identity_score=score, strong=score >= 0.8 and score - rival >= 0.25,
        ))
    if (
        len(witnesses) < 3
        or sum(p["strong"] for p in witnesses) < 2
        or onset - witnesses[-1]["video_ms"] > 150
        or len(absent) < 2
        or absent[-1] < onset
        or any(
            not visual.valid(f)
            for f in snapshots.values()
            if witnesses[0]["video_ms"] <= f["video_ms"] <= absent[-1]
        )
    ):
        return None
    return dict(portrait_witnesses=witnesses, absent_witness_ms=absent)


def _bind_native_reappearance(events, candidates, frames, observations, teams, diameter):
    if not observations:
        return
    snapshots = {f["video_ms"]: f for f in frames}
    claimed = []
    for event in events:
        marker = event.get("marker")
        transition = event.get("transition")
        if marker:
            claimed.append((event, marker["first_seen_ms"], marker["center_px"]))
        if transition and transition.get("glyph_witness_ms") and transition.get("glyph_center_px"):
            claimed.append((event, transition["glyph_witness_ms"][0], transition["glyph_center_px"]))
    proposals = []
    for event, markers in zip(events, candidates, strict=True):
        if event["location_source"] != "unknown" or not (
            event.get("predeath_departure") or event.get("opposing_marker_overlap")
        ):
            continue
        matches = []
        for marker in markers:
            if any(
                other is not event
                and abs(t - marker["first_seen_ms"]) <= 650
                and math.dist(center, marker["center_px"]) <= diameter / 2
                for other, t, center in claimed
            ):
                continue
            witness = _native_marker_witness(
                event, marker, observations, snapshots, teams[event["player_uid"]], diameter
            )
            if witness:
                matches.append((marker, witness))
        if len(matches) == 1:
            proposals.append((event, *matches[0]))
    for event, marker, witness in proposals:
        if any(
            other is not event
            and abs(candidate["first_seen_ms"] - marker["first_seen_ms"]) <= 650
            and math.dist(candidate["center_px"], marker["center_px"]) <= diameter / 2
            for other, candidate, _ in proposals
        ):
            continue
        event.update(
            position=marker["position"], location_source="observed_death_marker",
            marker=marker, native_marker_identity=witness,
        )


def measure(routes, source, life, surface=None, *, observations=()):
    """Read casualty evidence without changing player positions."""
    from .trajectory_v2 import minimap_players

    episodes = _episodes(routes, life)
    scope = minimap_players(routes)
    events = []
    for event in episodes:
        if scope is None or event["player_uid"] in scope:
            events.append(event)
        else:
            event.update(last_seen=None, position_basis="unknown")
    if not events:
        return episodes
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    reg = source.get("registration") or {}
    dia = source.get("avatar_diameter_px")
    samples = [_samples(e, frames, times) for e in events]
    candidates = [[] for _ in events]
    if reg.get("rect") and reg.get("homography") and dia:
        wanted = {s for group in samples for s in group}
        readings = {
            s: _crosses(roi, dia)
            for s, roi in visual._crops_at(source["media_path"], reg["rect"], wanted)
        }
        candidates = [
            _new_markers(e, ts, readings, reg, dia) for e, ts in zip(events, samples)
        ]
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    _bind(events, candidates, dia or 0, teams, reg)
    if reg.get("rect") and reg.get("homography") and dia:
        transitions.recover(routes, source, events, surface)
        for event in events:
            _revealed_cross(event, events, teams, frames, times, source)
        transitions.resolve_shared_claims(events, dia, teams)
        transitions.recover_shared_portraits(routes, source, events, surface, teams)
        _withhold_opposing_marker_overlap(events, teams, reg, dia)
        _bind_native_reappearance(events, candidates, frames, observations, teams, dia)
    for event, markers in zip(events, candidates, strict=True):
        _occluded_area(event, markers, routes, times, teams, reg, dia)
        if markers and event["location_source"] == "unknown":
            event["unattributed_marker_candidates"] = markers
        reading = event.get("transition") or event["marker"]
        if reading:
            x, y = reading["center_px"]
            rx, ry = reg["rect"][:2]
            rim = [
                visual.project(reg["homography"], (rx + x + dx, ry + y + dy))
                for dx, dy in [(dia / 2, 0), (0, dia / 2)]
            ]
            event["marker_radius_percent"] = max(
                math.dist(event["position"], p) for p in rim
            )
        event["position_basis"] = event["location_source"]
        if event["location_source"] == "observed_death_marker":
            event["position_basis"] = "cross_center"
            seen = event["last_seen"]
            marker = event["marker"]
            # The observer can animate the body cross after the living portrait
            # disappears. Keep both centers. A recent living center covered by
            # the same icon supplies the endpoint without following that animation.
            if (
                seen
                and not event.get("native_marker_identity")
                and abs(marker["first_seen_ms"] - seen["video_ms"]) <= 650
                and math.dist(seen["position"], marker["position"])
                <= event["marker_radius_percent"]
            ):
                event["position"] = list(seen["position"])
                event["position_basis"] = "last_portrait_confirmed_by_cross"
        if event["location_source"] == "last_seen_estimate":
            event["estimate_radius_percent"] = min(
                100.0,
                1.5 + SPEED * abs(event["last_seen"]["video_ms"] - event["video_ms"]),
            )
    return episodes


def apply(routes, source, life, surface=None):
    """Attach death events to one recovered round, retaining empty positions after death."""
    events = measure(routes, source, life, surface)
    times = [f["video_ms"] for f in routes["frames"]]
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    for event in events:
        event["resolved_survivor_frames"] = _survivor(routes, event, times, teams)
        event["anchored_frames"] = _anchor(routes, times, event, surface)
    routes["death_events"] = events
    return events
