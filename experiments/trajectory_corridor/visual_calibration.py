"""Offline visual corrections restricted to an existing motion calibration."""

from math import dist

import numpy as np

from src.vod_enrichment.alignment import valid_minimap_frame

from . import spatial_calibration as spatial
from . import visual_calibration_model as model

_HORIZON_MS = 300


def _estimate(times, xy, isolated, sections, offsets):
    """Average visual offsets, using a wider positional fit only near rest."""
    n = len(times)
    short, wide, earlier, later, energy = np.zeros((5, n))
    visual, slow_visual, displacement = np.zeros((3, n, 2))
    for shift in range(n):
        if shift and (times[shift:] - times[:-shift]).min() >= 2 * _HORIZON_MS:
            break
        left = slice(None, n - shift)
        right = slice(shift, None)
        for target, source in (
            ((left, right), (right, left)) if shift else ((left, left),)
        ):
            dt = times[source] - times[target]
            keep = isolated[source] & (sections[source] == sections[target])
            # A compact kernel has a zero slope at both ends of the window.
            w = np.maximum(1 - (dt / (2 * _HORIZON_MS)) ** 2, 0) ** 2 * keep
            wide[target] += w
            earlier[target] += w * (dt < 0)
            later[target] += w * (dt > 0)
            delta = xy[source] - xy[target]
            energy[target] += w * np.einsum("ij,ij->i", delta, delta)
            displacement[target] += w[:, None] * delta
            slow_visual[target] += w[:, None] * offsets[source]
            w = np.maximum(1 - (dt / _HORIZON_MS) ** 2, 0) ** 2 * keep
            short[target] += w
            visual[target] += w[:, None] * offsets[source]

    visual /= np.maximum(2, short)[:, None]
    mass = np.maximum(1, wide)
    displacement /= mass[:, None]
    slow_visual /= mass[:, None]
    # Demand evidence on both sides and taper to zero if local RMS motion
    # reaches the maximum allowed correction.
    quiet = np.minimum(1, np.minimum(earlier, later))
    quiet *= np.maximum(0, 1 - energy / mass / model.MAX_SHIFT**2)
    return model.limit(visual + quiet[:, None] * (displacement + slow_visual - visual))


def _track_offsets(
    times,
    track,
    native,
    live,
    reserved,
    boundaries,
    anchors,
    confidence,
    params,
    agent,
    stabilized,
):
    n = len(times)
    active, cuts, isolated, receive = np.zeros((4, n), dtype=bool)
    raw, xy, offsets = np.zeros((3, n, 2))
    scores = []
    for i, (t, p, q) in enumerate(zip(times, track, native, strict=True)):
        uid = p["player_uid"]
        key = uid, t
        if not (
            live[i]
            and spatial._clear(p, t, reserved)
            and q.get("life_state") in ("alive", "unknown")
        ):
            continue
        ids = p.get("observation_ids", ())
        a = anchors.get(ids[0]) if len(ids) == 1 else None
        owned = bool(a and a.index == i and a.uid == uid)
        if not owned and (
            ids or q.get("observation_ids") or p.get("method") == "v2_track_assignment"
        ):
            continue
        active[i] = True
        raw[i] = p["position"]
        xy[i] = stabilized.get(key, p["position"])
        if owned and a.clearance >= 0.75:
            isolated[i] = True
            scores.append(confidence[ids[0]])
        receive[i] = (
            key in stabilized
            and dist(xy[i], raw[i]) > 1e-10
            and (owned or p.get("method") == "v2_bracket")
            and p.get("position_source") != "prior_only"
        )
        cuts[i] = t in boundaries or any(
            row.get("break_before")
            or row.get("boundary_reason")
            or (
                i and row.get("life_segment_id") != stream[i - 1].get("life_segment_id")
            )
            for row, stream in ((p, track), (q, native))
        )
    if not isolated.any() or not receive.any():
        return {}
    offsets[isolated] = model.predict(params, agent, raw[isolated], scores)
    # Keep the same discontinuity checks as the original motion fit.
    ticks = np.asarray(times, dtype=float)
    dt = np.diff(ticks)
    cuts |= ~active
    cuts[1:] |= (
        ~active[:-1]
        | (dt > 120)
        | (np.linalg.norm(np.diff(raw, axis=0), axis=1) > 0.012 * dt + 0.2)
    )
    step = _estimate(ticks, xy, isolated, np.cumsum(cuts), offsets)
    receive &= np.linalg.norm(step, axis=1) > 1e-9
    return {int(i): (xy[i] + step[i]).tolist() for i in np.flatnonzero(receive)}


def calibrate(raw, route, source, profile, *, previous=None):
    """Refine the motion-stabilized mapping without adding or deleting slots.

    The caller supplies a frozen profile from visual_calibration_fit and the
    same complete previous review used for motion stabilization. Passing no
    review selects the original V2 stream with no prior accepted positions.
    """
    params = model.parameters(profile)
    result = spatial.calibrate(
        raw, route, source, profile, previous=previous, stabilize=True
    )
    if not result:
        return result
    layout = spatial._layout(raw, route, source)
    surface = spatial.registered_artwork(source)
    if surface is None:
        return result
    reserved = spatial._fixed(raw, route, previous)
    anchors = spatial._anchors(raw, route, layout, reserved, include_crowded=True)
    boundaries = spatial._detector_boundaries(raw)
    confidence = {
        d["detection_id"]: d["detector_score"]
        for tick in raw["observations"]
        for d in tick["detections"]
        if d["detection_id"] in anchors
    }
    invalid = {
        tick["video_ms"]
        for tick in raw["observations"]
        if not valid_minimap_frame(tick)
        or tick.get("roi_px") != layout.rect
        or tick.get("segment_id") is None
    }
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    route_live = [valid_minimap_frame(f) for f in frames]
    live = [ok and t not in invalid for ok, t in zip(route_live, times)]
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    originals = [{p["player_uid"]: p for p in f["players"]} for f in raw["frames"]]
    positions = [
        spatial._positions(f["players"], t, reserved) for f, t in zip(frames, times)
    ]
    for player in route["roster"]:
        uid = player["player_uid"]
        track = [row[uid] for row in rows]
        native = [row[uid] for row in originals]
        proposed = _track_offsets(
            times,
            track,
            native,
            live,
            reserved,
            boundaries,
            anchors,
            confidence,
            params,
            player["agent"],
            result,
        )
        if not proposed:
            continue
        targets = {}
        weights = [0.0] * len(times)
        for i, xy in proposed.items():
            if (
                spatial._xy(xy)
                and dist(xy, track[i]["position"]) <= 0.4 * layout.diameter
                and surface.distance_at(xy) <= 0.55
            ):
                targets[i] = xy
                weights[i] = 1.0
        spatial._fade(times, weights)
        # Use the stabilized positions as immutable path limits. The second
        # pass cannot reintroduce a fast step eliminated by the first.
        current = [
            result.get((uid, t), row.get(uid)) if valid else None
            for row, t, valid in zip(positions, times, route_live)
        ]
        limited = spatial.constrain(
            surface, times, track, current, targets, weights, spatial._FADE_MS
        )
        for i, xy in limited.items():
            result[uid, times[i]] = xy
    return result
