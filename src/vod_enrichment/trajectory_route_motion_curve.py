"""Reconstruct a bounded gap from its endpoints and independently measured local motion."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from statistics import median

from . import trajectory_route_peer_motion as peers
from .trajectory_route_appearance import valid
from .trajectory_routes import SPEED


FILL_METHODS = {"bracketed_motion", "long_gap_visual_prior"}
LOCAL_WINDOW_MS = 630.0


def _velocity(samples, anchor):
    points = [p for p in samples if 70 <= abs(p[0] - anchor[0]) <= LOCAL_WINDOW_MS]
    if (
        len(points) < 2
        or min(abs(p[0] - anchor[0]) for p in points) > LOCAL_WINDOW_MS / 2
    ):
        return None
    # Anchored median slopes reduce the effect of center jitter and a single noisy detection.
    return [
        median((p[j] - anchor[j]) / (p[0] - anchor[0]) for p in points) for j in (1, 2)
    ]


def fit(left, right):
    """Return tangent corrections to a straight line, in normalized map units."""
    a, b = left[-1], right[0]
    dt = b[0] - a[0]
    if dt <= 0:
        return None
    chord = [(y - x) / dt for x, y in zip(a[1:], b[1:])]
    v0, v1 = _velocity(left, a), _velocity(right, b)
    if v0 is None or v1 is None or math.hypot(*chord) >= SPEED:
        return None
    # Every derivative of a cubic Bezier is a convex combination of these
    # three velocities. Contract toward the chord until all three are feasible.
    weight = min(1.0, 1600.0 / dt)
    middle = [3 * v - x - y for v, x, y in zip(chord, v0, v1)]
    for control in (v0, middle, v1):
        delta = [v - m for v, m in zip(control, chord)]
        if math.hypot(*(m + weight * d for m, d in zip(chord, delta))) <= SPEED:
            continue
        length2 = sum(d * d for d in delta)
        dot = sum(m * d for m, d in zip(chord, delta))
        slack = SPEED**2 - sum(m * m for m in chord)
        weight = min(weight, (math.sqrt(dot * dot + length2 * slack) - dot) / length2)
    return [
        [dt * weight * (v - m) for v, m in zip(velocity, chord)]
        for velocity in (v0, v1)
    ]


def position(start, end, corrections, fraction):
    u = fraction
    return [
        x + (y - x) * u + u * (1 - u) * ((1 - u) * a - u * b)
        for x, y, a, b in zip(start, end, *corrections)
    ]


def _measured(p):
    return (
        p.get("position") is not None
        and p.get("position_source") in ("observed", "tracked")
        and (
            p.get("identity_status") == "assigned"
            or p.get("method") in ("one_sided_native_flow", "bidirectional_native_flow")
            and any(q.get("observation_ids") for q in p.get("support", []))
        )
    )


def _segments(frames, states):
    start = None
    for i, (f, p) in enumerate(zip(frames, states)):
        live = valid(f) and p["life_state"] != "dead" and p.get("position") is not None
        cut = i and (
            p.get("break_before")
            or f["round_uid"] != frames[i - 1]["round_uid"]
            or f["video_ms"] - frames[i - 1]["video_ms"] > 300
            or p.get("life_segment_id") != states[i - 1].get("life_segment_id")
        )
        if start is not None and (not live or cut):
            yield start, i
            start = None
        if live and start is None:
            start = i
    if start is not None:
        yield start, len(frames)


def _samples(times, states, indices, anchor, reverse):
    # Thin dense tracking samples outward from the anchor so one burst cannot dominate.
    chosen = [anchor]
    for i in reversed(indices) if reverse else indices:
        if abs(times[chosen[-1]] - times[i]) >= 70:
            chosen.append(i)
    return [(times[i], *states[i]["position"]) for i in sorted(chosen)]


def edge_motion(samples, anchor):
    """Estimate velocity and its persistence from the visible side of a gap."""
    nearby = [p for p in samples if 70 <= abs(p[0] - anchor[0]) <= LOCAL_WINDOW_MS]
    if not nearby:
        return None
    points = [anchor, *nearby]
    offsets = [p[0] - anchor[0] for p in points]
    weights = [math.exp(-abs(dt) / 200.0) for dt in offsets]
    mass = sum(weights)
    mean_time = sum(w * t for w, t in zip(weights, offsets)) / mass
    variance = sum(w * (t - mean_time) ** 2 for w, t in zip(weights, offsets))
    # The intercept is free in the fit so noise in the last center does not
    # tilt every velocity sample. The output path still starts at that center.
    velocity = [
        sum(
            w * (t - mean_time) * (p[j] - anchor[j])
            for w, t, p in zip(weights, offsets, points)
        )
        / variance
        for j in (1, 2)
    ]
    intercept = [
        sum(w * (p[j] - v * t) for w, p, t in zip(weights, points, offsets)) / mass
        for j, v in enumerate(velocity, 1)
    ]
    residual = (
        sum(
            w
            * sum(
                (p[j + 1] - intercept[j] - v * t) ** 2 for j, v in enumerate(velocity)
            )
            for w, p, t in zip(weights, points, offsets)
        )
        / mass
    )
    signal = sum(v * v for v in velocity) * variance / mass
    # Subpixel residual on a slow, almost stationary icon alone is weak evidence.
    coherence = signal / (signal + residual + 0.2**2)
    decay_ms = 250.0 + 1250.0 * coherence
    if len(nearby) == 1:
        displacement2 = math.dist(anchor[1:], nearby[0][1:]) ** 2
        velocity = [v * displacement2 / (displacement2 + 1.0) for v in velocity]
    if math.hypot(*velocity) > SPEED:
        return None
    return velocity, decay_ms


def project_velocity(anchor, velocity, elapsed, decay_ms=800.0):
    """Continue from the observed center, with velocity decaying toward zero."""
    horizon = math.copysign(-decay_ms * math.expm1(-abs(elapsed) / decay_ms), elapsed)
    return [v + horizon * d for v, d in zip(anchor, velocity)]


def edge_position(origin, velocity, decay_ms, elapsed, contact=None, displacement=None):
    if contact is None or displacement is None:
        return project_velocity(origin, velocity, elapsed, decay_ms)
    # Close icons make a freely continuing individual track less certain.
    persistence = (1 - contact.proximity) * decay_ms + contact.proximity * 250.0
    free = project_velocity(origin, velocity, elapsed, persistence)
    return [
        (1 - contact.weight) * p + contact.weight * (a + d)
        for p, a, d in zip(free, origin, displacement)
    ]


def _write(point, state, index, method):
    delta = math.dist(point, state["position"])
    state.update(position=point, motion_curve_index=index, method=method)
    uncertainty = dict(state.get("uncertainty") or {})
    radius = min(100.0, (uncertainty.get("radius_percent") or 0.0) + delta)
    state["uncertainty"] = dict(
        uncertainty, radius_percent=radius, full_map=radius >= 100.0, basis=method
    )


def _edges(times, states, start, stop, anchors, surface, records, teammates):
    if not anchors:
        return
    for anchor, edge, direction in (
        (anchors[0], start, -1),
        (anchors[-1], stop - 1, 1),
    ):
        span = abs(times[edge] - times[anchor])
        if not 0 < span <= 1500:
            continue
        # A short interval next to another located life/cut has a separate
        # displacement contract. Never move its boundary coordinate.
        outside = edge + direction
        if 0 <= outside < len(times) and (
            states[outside].get("position") is not None
            or states[outside]["life_state"] == "dead"
        ):
            continue
        indices = range(anchor + direction, edge + direction, direction)
        origin = states[anchor]["position"]
        if any(
            states[i].get("method")
            not in ("short_visual_hold", "one_sided_visual_prior")
            or math.dist(states[i]["position"], origin) > 1e-5
            for i in indices
        ):
            continue
        if direction == 1:
            low = bisect_left(times, times[anchor] - LOCAL_WINDOW_MS, start, anchor)
            samples = _samples(
                times, states, anchors[bisect_left(anchors, low) : -1], anchor, True
            )
            endpoint = samples[-1]
        else:
            high = bisect_right(times, times[anchor] + LOCAL_WINDOW_MS, anchor, stop)
            samples = _samples(
                times, states, anchors[1 : bisect_left(anchors, high)], anchor, False
            )
            endpoint = samples[0]
        model = edge_motion(samples, endpoint)
        if model is None:
            continue
        velocity, decay_ms = model
        candidate = peers.contact(teammates, samples, endpoint)
        # Track one companion for the whole interval; crossing a peer gap must
        # never switch the estimate to a different player midway.
        if candidate and candidate.displacement(times[edge]) is None:
            candidate = None
        points = [
            edge_position(
                origin,
                velocity,
                decay_ms,
                times[i] - times[anchor],
                candidate,
                candidate.displacement(times[i]) if candidate else None,
            )
            for i in indices
        ]
        if math.dist(origin, points[-1]) < 0.03 or any(
            not all(0 <= c <= 100 for c in pt)
            or surface
            and surface.distance_at(pt) > max(0.75, surface.distance_at(origin))
            for pt in points
        ):
            continue
        index = len(records)
        records.append(
            dict(
                player_uid=states[anchor]["player_uid"],
                anchor_ms=times[anchor],
                edge_ms=times[edge],
                velocity=velocity,
                decay_ms=decay_ms,
                support_pts=[v[0] for v in samples],
            )
        )
        if candidate:
            records[index]["teammate_motion"] = dict(
                player_uid=candidate.uid,
                weight=candidate.weight,
                proximity=candidate.proximity,
                support_pts=candidate.track.support_times(
                    [s[0] for s in samples] + [times[i] for i in indices],
                    candidate.segment,
                ),
            )
        for i, pt in zip(indices, points):
            method = "relative_velocity_prior" if candidate else "damped_velocity_prior"
            _write(pt, states[i], index, method)


def _refine(times, states, start, stop, surface, records, teammates):
    anchors = [i for i in range(start, stop) if _measured(states[i])]
    _edges(times, states, start, stop, anchors, surface, records, teammates)
    named = [i for i in anchors if states[i]["identity_status"] == "assigned"]
    for a, b in zip(anchors, anchors[1:]):
        duration = times[b] - times[a]
        if b == a + 1 or not 100 <= duration <= 3500:
            continue
        interior = states[a + 1 : b]
        if any(
            p.get("method") not in FILL_METHODS or p.get("navigation") for p in interior
        ):
            continue
        low = bisect_left(times, times[a] - LOCAL_WINDOW_MS, start, a)
        high = bisect_right(times, times[b] + LOCAL_WINDOW_MS, b, stop)
        left = _samples(
            times,
            states,
            named[bisect_left(named, low) : bisect_left(named, a)],
            a,
            True,
        )
        right = _samples(
            times,
            states,
            named[bisect_right(named, b) : bisect_left(named, high)],
            b,
            False,
        )
        corrections = fit(left, right)
        if not corrections:
            continue
        p0, p1 = states[a]["position"], states[b]["position"]
        points = []
        for i, p in enumerate(interior, a + 1):
            u = (times[i] - times[a]) / duration
            linear = [(1 - u) * x + u * y for x, y in zip(p0, p1)]
            # Another stage may already have applied a constraint to this span.
            if math.dist(linear, p["position"]) > 1e-5:
                break
            pt = position(p0, p1, corrections, u)
            if (
                not all(0 <= v <= 100 for v in pt)
                or surface
                and surface.distance_at(pt)
                > max(0.75, surface.distance_at(p["position"]))
            ):
                break
            points.append(pt)
        if (
            len(points) != len(interior)
            or max(math.dist(pt, p["position"]) for pt, p in zip(points, interior))
            < 0.12
        ):
            continue
        index = len(records)
        records.append(
            dict(
                kind="interpolation",
                player_uid=states[a]["player_uid"],
                start_ms=times[a],
                end_ms=times[b],
                left_pts=[v[0] for v in left],
                right_pts=[v[0] for v in right],
                tangent_corrections=corrections,
            )
        )
        for pt, p in zip(points, interior):
            method = (
                "motion_curve_interpolation"
                if p["position_source"] == "interpolated"
                else "motion_curve_prior"
            )
            _write(pt, p, index, method)


def apply(routes, surface):
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    records = routes.setdefault("motion_curves", [])
    columns = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            columns[p["player_uid"]].append(p)
    teammates = peers.team_tracks(frames, routes["roster"], columns)
    for uid, states in columns.items():
        for start, stop in _segments(frames, states):
            _refine(times, states, start, stop, surface, records, teammates[uid])
