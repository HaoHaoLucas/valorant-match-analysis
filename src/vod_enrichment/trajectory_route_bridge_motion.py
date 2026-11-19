"""Estimate progress and turns across a missing interval from motion outside it."""

from itertools import groupby
from bisect import bisect_left, bisect_right

import math

import numpy as np

from . import trajectory_route_motion_curve as motion
from .trajectory_route_prior import _feasible
from .trajectory_routes import SPEED


def samples_at_edge(votes, anchor, before):
    at = anchor["video_ms"]
    groups = {}
    for t, xy in votes:
        elapsed = (at - t) if before else (t - at)
        if 70 <= elapsed <= motion.LOCAL_WINDOW_MS:
            groups.setdefault(t, []).append(xy)
    samples = [(at, *anchor["position"])]
    for t in sorted(groups, reverse=before):
        xys = groups[t]
        xy = np.mean(xys, axis=0)
        dt = abs(t - samples[-1][0])
        if (
            any(math.dist(q, xy) > 0.5 for q in xys)
            or math.dist(xy, samples[-1][1:]) > SPEED * dt + 0.5
        ):
            break
        if dt >= 70:
            samples.append((t, *xy))
    return samples


def edge(votes, anchor, before):
    if anchor is None or anchor.get("shared_members") or anchor.get("inherited_method"):
        return None
    samples = samples_at_edge(votes, anchor, before)
    if len(samples) < 3 or abs(samples[0][0] - samples[-1][0]) < 250:
        return None
    fit = motion.edge_motion(samples, samples[0])
    if not fit:
        return None
    velocity, persistence = fit
    return dict(
        velocity=velocity, decay_ms=persistence, support_ms=[q[0] for q in samples]
    )


def retime(path, duration, left, right):
    """Keep the endpoints, every corner and the speed limit, including on a historical path."""
    if left is None and right is None or path is None or duration <= 0:
        return None
    vertices, ticks = path
    if len(ticks) < 2 or ticks[-1] <= 0 or ticks[0] != 0 or (np.diff(ticks) <= 0).any():
        return None
    phase = np.asarray(ticks) / ticks[-1]
    distances = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    speeds = distances / (np.diff(phase) * duration)
    if max(speeds) > SPEED + 1e-8 or distances.sum() < 0.5:
        return None
    slopes = []
    for evidence, index in ((left, 0), (right, -1)):
        if evidence is None or speeds[index] < 1e-8:
            slopes.append(0.0)
            continue
        delta = (
            (vertices[1] - vertices[0]) if index == 0 else (vertices[-1] - vertices[-2])
        )
        along = max(0.0, float(np.dot(evidence["velocity"], delta)) / distances[index])
        # Use a bounded endpoint slope; the influence of a measured velocity
        # diminishes as the interval grows longer than its observed persistence.
        weight = min(1.0, 4 * evidence["decay_ms"] / duration)
        slopes.append(weight * (min(2.0, along / speeds[index]) - 1))
    if max(map(abs, slopes)) < 1e-5:
        return None

    def warp(u):
        return u + u * (1 - u) * ((1 - u) * slopes[0] - u * slopes[1])

    # This monotone cubic maps new clock time to old progress. Include every
    # original vertex before linearizing the clock, so bends cannot be cut.
    grid = np.linspace(0.0, 1.0, max(3, math.ceil(duration / 150) + 1))
    base = np.unique(np.r_[phase, warp(grid)])
    base[0], base[-1] = 0.0, 1.0
    lo, hi = np.zeros(len(base)), np.ones(len(base))
    for _ in range(35):
        mid = (lo + hi) / 2
        lower = warp(mid) < base
        lo = np.where(lower, mid, lo)
        hi = np.where(lower, hi, mid)
    target = (lo + hi) / 2
    target[0], target[-1] = 0.0, 1.0
    points = np.column_stack([np.interp(base, phase, vertices[:, k]) for k in (0, 1)])
    dt0, dt1 = np.diff(base), np.diff(target)
    minimum = np.linalg.norm(np.diff(points, axis=0), axis=1) / (SPEED * duration)
    faster = (dt1 < minimum) & (dt1 < dt0)
    weight = 1.0
    if faster.any():
        slack = np.maximum(0.0, dt0[faster] - minimum[faster])
        reduction = dt0[faster] - dt1[faster]
        weight = min(weight, float(np.min(slack / reduction)))
    times = base + weight * (target - base)
    if (np.diff(times) <= 0).any() or max(abs(times - base)) * duration < 10.0:
        return None
    return (points, times), dict(
        endpoint_slope_adjustments=slopes,
        speed_limit_weight=weight,
        maximum_time_shift_ms=float(max(abs(times - base)) * duration),
    )


def _direction_bridge(path, duration, left, right, surface):
    """Integrate endpoint velocity residuals while conditioning displacement on both positions."""
    vertices, knots = path
    if knots[-1] == 0:
        if not np.allclose(vertices, vertices[0]):
            return None
        vertices, knots = vertices[[0, -1]], np.array([0.0, 1.0])
    knots = knots / knots[-1]
    phase = np.unique(
        np.r_[knots, np.linspace(0, 1, max(3, math.ceil(duration / 150) + 1))]
    )
    base = np.column_stack([np.interp(phase, knots, col) for col in vertices.T])
    correction = np.zeros_like(base)
    for fit, before in ((left, True), (right, False)):
        if fit is None:
            continue
        sample_ms = min(300.0, duration / 4)
        sign = 1 if before else -1
        endpoint = vertices[0 if before else -1]
        near = sample_ms / duration if before else 1 - sample_ms / duration
        adjacent = np.array([np.interp(near, knots, col) for col in vertices.T])
        tangent = sign * (adjacent - endpoint) / sample_ms
        residual = np.asarray(fit["velocity"]) - tangent
        u = phase if before else 1 - phase
        decay = fit["decay_ms"]
        # The first term integrates an exponentially decaying velocity. Removing
        # its linear drift gives zero displacement correction at both named ends.
        influence = decay * (
            -np.expm1(-u * duration / decay) + u * np.expm1(-duration / decay)
        )
        correction += sign * influence[:, None] * residual
    shift = float(np.linalg.norm(correction, axis=1).max())
    for weight in (1.0, 0.5, 0.25, 0.125):
        if weight * shift < 0.1:
            break
        candidate = base + weight * correction
        candidate[[0, -1]] = base[[0, -1]]
        if _feasible(candidate, base, phase, duration, surface):
            return (candidate, phase), dict(
                weight=weight, maximum_offset=weight * shift
            )
    return None


def refine(path, duration, left, right, surface):
    if path is None or (left is None and right is None) or duration <= 0:
        return None
    timed = retime(path, duration, left, right)
    adjusted = timed[0] if timed else path
    curve = _direction_bridge(adjusted, duration, left, right, surface)
    if not (timed or curve):
        return None
    support = dict(
        kind="edge_velocity_bridge" if curve else "edge_pace", before=left, after=right
    )
    if timed:
        support["timing"] = timed[1]
    if curve:
        adjusted, support["direction"] = curve
    return adjusted, support


# These interiors already have an estimated route. Observed centers, group
# measurements and weak subject locations supported by live teammates are knots.
_FILLED = motion.FILL_METHODS | {
    "inferred_prior_path",
    "historical_route_prior",
    "interpolated_occluded_portraits",
    "prior_bridged_to_occluded_portrait",
    "motion_curve_interpolation",
    "motion_curve_prior",
}


def _filled(s):
    return (
        s.get("position_source") in ("interpolated", "prior_only")
        and s.get("method", "").removeprefix("motion_consistent_") in _FILLED
        and not (
            s.get("observation_ids")
            or s.get("group_evidence_ids")
            or s.get("motion_model")
            or s.get("verified_displacement")
        )
    )


def _flow_roots(state):
    if state.get("method") not in (
        "one_sided_native_flow",
        "bidirectional_native_flow",
    ):
        return set()
    return {
        root
        for item in state.get("support", [])
        for root in item.get("observation_ids", [])
    }


def _named_sample(s):
    return s.get("identity_status") == "assigned" and (
        s.get("position_source") == "observed"
        and bool(s.get("observation_ids"))
        or s.get("method") in ("reacquired_portrait", "reacquired_portrait_fragment")
    )


def _route_edge(times, states, i, start, stop, before):
    endpoint = states[i]
    if endpoint.get("position_source") not in ("observed", "tracked"):
        return None
    roots = _flow_roots(endpoint)
    if not (_named_sample(endpoint) or roots):
        return None
    indices = (
        range(
            i - 1,
            bisect_left(times, times[i] - motion.LOCAL_WINDOW_MS, start, i) - 1,
            -1,
        )
        if before
        else range(
            i + 1, bisect_right(times, times[i] + motion.LOCAL_WINDOW_MS, i + 1, stop)
        )
    )
    votes = []
    for j in indices:
        q = states[j]
        if (
            states[j + 1 if before else j].get("verified_displacement")
            or q.get("position_source") == "group_shared"
        ):
            break
        # An ambiguous optical-flow track can supply velocities only through
        # repeated measurements tied to its own detector seed.
        if roots:
            same = roots.intersection(
                _flow_roots(q) | set(q.get("observation_ids") or ())
            )
        else:
            same = _named_sample(q)
        if same:
            votes.append((times[j], q["position"]))
    return edge(votes, dict(position=endpoint["position"], video_ms=times[i]), before)


def apply(routes, surface):
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    columns = {p["player_uid"]: [] for p in routes["roster"]}
    for frame in frames:
        for p in frame["players"]:
            columns[p["player_uid"]].append(p)
    records = routes.setdefault("velocity_bridges", [])
    for uid, states in columns.items():
        for start, stop in motion._segments(frames, states):
            for filled, group in groupby(
                range(start, stop), key=lambda i: _filled(states[i])
            ):
                if not filled:
                    continue
                indices = list(group)
                a, b = indices[0] - 1, indices[-1] + 1
                if a < start or b >= stop or states[b].get("verified_displacement"):
                    continue
                if any(
                    states[i].get("position_source")
                    not in ("observed", "tracked", "group_shared")
                    for i in (a, b)
                ):
                    continue
                duration = times[b] - times[a]
                if not 250 <= duration <= 10500:
                    continue
                left = _route_edge(times, states, a, start, stop, True)
                right = _route_edge(times, states, b, start, stop, False)
                if left is None and right is None:
                    continue
                points = np.array([s["position"] for s in states[a : b + 1]])
                phase = (np.asarray(times[a : b + 1]) - times[a]) / duration
                fit = refine((points, phase), duration, left, right, surface)
                if fit is None:
                    continue
                (path, clock), support = fit
                xy = np.column_stack(
                    [np.interp(phase[1:-1], clock, col) for col in path.T]
                )
                shifts = np.linalg.norm(xy - points[1:-1], axis=1)
                if max(shifts) < 0.1:
                    continue
                index = len(records)
                records.append(
                    dict(player_uid=uid, start_ms=times[a], end_ms=times[b], **support)
                )
                for i, pt, shift in zip(indices, xy, shifts):
                    s = states[i]
                    s.update(
                        position=pt.tolist(),
                        motion_model=support["kind"],
                        velocity_bridge_index=index,
                    )
                    if (uncertainty := s.get("uncertainty")) is not None:
                        old_radius = uncertainty.get("radius_percent")
                        if old_radius is not None:
                            radius = min(100.0, old_radius + float(shift))
                            s["uncertainty"] = dict(
                                uncertainty,
                                radius_percent=radius,
                                full_map=radius >= 100.0,
                            )
    return records
