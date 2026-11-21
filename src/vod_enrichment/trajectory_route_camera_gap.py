"""Conditional map-space estimates when a live camera temporarily omits the minimap."""

from __future__ import annotations

from collections import defaultdict
from importlib.util import find_spec
from itertools import groupby
import math
from pathlib import Path
import re

import cv2
import numpy as np

from . import smoke_layout
from . import trajectory_route_appearance as visual
from . import trajectory_route_fragments as fragments
from . import trajectory_route_motion_curve as motion
from . import trajectory_route_clock_prefix as prefix
from . import trajectory_route_camera_peers as peers
from . import trajectory_route_camera_portraits as portraits
from . import trajectory_route_bridge_motion as bridge_motion
from .trajectory_route_portrait_bank import _palette
from .media import frames
from .trajectory_reconstruction import map_image
from .trajectory_routes import SPEED


def _header(ocr, image):
    height, width = image.shape[:2]
    crop = image[
        round(height * 0.002) : round(height * 0.068),
        round(width * 0.397) : round(width * 0.605),
    ]
    text, _ = ocr(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR))
    tokens = [
        s.upper().replace(" ", "")
        for _, s, confidence in (text or ())
        if confidence >= 0.85
    ]
    rounds = {int(s[5:]) for s in tokens if re.fullmatch(r"ROUND\d{1,2}", s)}
    clocks = {
        int(s[0]) * 60 + int(s[2:]) for s in tokens if re.fullmatch(r"[01]:[0-5]\d", s)
    }
    if len(rounds) == len(clocks) == 1:
        return rounds.pop(), clocks.pop()
    return None


def _live_clock(readings, left, right):
    if (
        len(readings) < 3
        or readings[0][0] > left + 500
        or readings[-1][0] < right - 500
    ):
        return False
    if len({r for _, r, _ in readings}) != 1:
        return False
    advanced = 0
    switches = 0
    for (t0, _, c0), (t1, _, c1) in zip(readings, readings[1:]):
        dt = (t1 - t0) / 1000
        if not 0 < dt <= 1.6:
            return False
        if c0 <= 2 and c1 >= 98:
            switches += 1
            if switches > 1 or abs(dt - (c0 + 100 - c1)) > 1.15:
                return False
        elif c1 > c0 or abs(c0 - c1 - dt) > 1.15:
            return False
        else:
            advanced += c0 - c1
    return advanced >= max(2, (right - left) / 1000 - 2)


def _gaps(native):
    for present, group in groupby(
        range(len(native)), key=lambda i: visual.valid(native[i])
    ):
        ids = list(group)
        if present or ids[-1] + 1 == len(native):
            continue
        begin, end = ids[0], ids[-1] + 1
        duration = native[end]["video_ms"] - native[begin]["video_ms"]
        if 1500 <= duration <= 10000:
            yield begin, end


def _verified_window(clock, round_uid, right):
    expected = re.search(r"(?:^|-)r(\d+)$", round_uid)
    for start, (t, number, _) in enumerate(clock):
        if t >= right or (expected and int(expected[1]) != number):
            continue
        suffix = clock[start:]
        if _live_clock(suffix, t, right + 1000):
            return suffix
    return []


def _consistent_endpoint(votes, edge, before):
    seq = sorted(votes, key=lambda q: abs(q[0] - edge))
    for t, point in seq:
        if abs(t - edge) > 2000:
            break
        for other, xy in seq:
            elapsed = (t - other) if before else (other - t)
            if 120 <= elapsed <= 1000 and math.dist(point, xy) <= SPEED * elapsed + 1:
                return dict(video_ms=t, position=point, supporting_ms=other)
    return None


def _curve(a, b, surface):
    if a is None or b is None:
        return None
    duration = b["video_ms"] - a["video_ms"]
    if duration <= 0 or math.dist(a["position"], b["position"]) > SPEED * duration:
        return None
    if surface:
        path = surface.bridge(a["position"], b["position"], duration, SPEED)
        if path is not None:
            return path
        if not surface.straight_clear(a['position'], b['position']):
            return None
    return np.asarray([a["position"], b["position"]]), np.asarray(
        [0.0, math.dist(a["position"], b["position"])]
    )


def _edge_motion(votes, anchor, before, surface):
    """Estimate one-sided motion only from consistent, distinct source timestamps."""
    origin = anchor["position"]
    sign = 1 if before else -1
    samples = bridge_motion.samples_at_edge(votes, anchor, before)
    if len(samples) < 3:
        return None
    fit = motion.edge_motion(samples, samples[0])
    if fit is None:
        return None
    velocity, decay = fit
    # Exponential decay stays on this segment for any elapsed time.
    limit = [x + sign * v * decay for x, v in zip(origin, velocity)]
    length = math.dist(origin, limit)
    if length < 0.2 or not all(0 <= v <= 100 for v in limit):
        return None
    if surface is not None:
        clearance = max(0.75, surface.distance_at(origin))
        if any(
            surface.distance_at(p) > clearance
            for p in np.linspace(origin, limit, math.ceil(2 * length) + 1)
        ):
            return None
    return dict(velocity=velocity, decay_ms=decay, support_ms=[s[0] for s in samples])


def _estimate(t, a, b, path, edge_motion=None):
    if a is None and b is None:
        return None
    if (a is not None and t < a["video_ms"]) or (b is not None and t > b["video_ms"]):
        return None
    if a is None or b is None:
        anchor = a or b
        elapsed = t - anchor["video_ms"]
        origin = anchor["position"]
        xy = (
            motion.project_velocity(
                origin, edge_motion["velocity"], elapsed, edge_motion["decay_ms"]
            )
            if edge_motion
            else list(origin)
        )
        return xy, min(100.0, 2 + SPEED * abs(elapsed) + math.dist(xy, origin))
    if path is None:
        return None
    points, arc = path
    alpha = (t - a["video_ms"]) / (b["video_ms"] - a["video_ms"])
    xy = [float(np.interp(alpha * arc[-1], arc, points[:, k])) for k in (0, 1)]
    # Both reachable disks bound the location if identity, life and speed hold.
    bounds = [
        2
        + anchor.get("region_radius", 0)
        + SPEED * abs(t - anchor["video_ms"])
        + math.dist(xy, anchor["position"])
        for anchor in (a, b)
    ]
    return xy, min(100.0, *bounds)


def _read_context(source, reg, reference, gallery, ocr, left, right, learned=None):
    bank, features, disk, radius = gallery
    x, y, width, height = reg["rect"]
    votes = [defaultdict(list), defaultdict(list)]
    model_votes = [defaultdict(dict), defaultdict(dict)]
    clock = []
    previous = -math.inf
    for t, frame in frames(
        Path(source["media_path"]), max(0, left - 2300), right + 2300, fps=4
    ):
        if t - previous >= 700:
            previous = t
            if (value := _header(ocr, frame)) is not None:
                clock.append((t, *value))
        if not bank or left <= t < right:
            continue
        roi = frame[y : y + height, x : x + width]
        if not smoke_layout.check(roi, reference)["coordinate_transform_valid"]:
            continue
        matched = visual.match_frame(roi, bank, features, disk, radius, reg)
        matched = {
            uid: m
            for uid, m in matched.items()
            if m["similarity"] >= 0.78
            and min(m["location_margin"], m["identity_margin"]) >= 0.08
        }
        side = int(t >= right)
        for uid, m in matched.items():
            votes[side][uid].append((t, m["position"]))
        if learned is not None and matched:
            model, roster, palette = learned
            diameter = source["avatar_diameter_px"]
            extra = portraits.bind(
                model.read(roi, diameter), matched, roster, palette, diameter, reg
            )
            for uid, item in extra.items():
                model_votes[side][uid][t] = item
    return clock, votes, model_votes


def _add_registered_anchors(native, begin, end, left, right, votes):
    for side, indices, edge in (
        (0, range(begin - 1, -1, -1), left),
        (1, range(end, len(native)), right),
    ):
        for i in indices:
            f = native[i]
            if abs(f["video_ms"] - edge) > 2200 or not visual.valid(f):
                break
            for p in native[i]["players"]:
                if visual.named_root(p) or (
                    p.get("identity_status") == "assigned"
                    and p.get("position") is not None
                    and p.get("method")
                    in ("reacquired_portrait", "reacquired_portrait_fragment")
                ):
                    votes[side][p["player_uid"]].append((f["video_ms"], p["position"]))


def _clip_endpoint_votes(native, start, step, uid, votes):
    """Keep a position and its witness on the boundary player's side of a life or movement break."""
    if not votes:
        return []
    farthest = min(t for t, _ in votes) if step < 0 else max(t for t, _ in votes)
    segment = None
    following = None
    for i in range(start, -1 if step < 0 else len(native), step):
        frame = native[i]
        t = frame["video_ms"]
        if step * (t - farthest) > 0:
            break
        state = next(p for p in frame["players"] if p["player_uid"] == uid)
        life = state.get("life_segment_id")
        if (
            state["life_state"] == "dead"
            or (segment and life and life != segment)
            or (following and frame["round_uid"] != following["round_uid"])
        ):
            if following is None:
                return []
            bound = following["video_ms"]
            return [z for z in votes if step * (z[0] - bound) <= 0]
        # A confirmed displacement belongs to the post-event position at time t.
        if state.get("verified_displacement"):
            return [(v, xy) for v, xy in votes if (v >= t if step < 0 else v < t)]
        segment = life or segment
        following = frame
    return votes


def _portrait_votes(records, native, start, step, uid, clock):
    votes = [
        (t, item["position"])
        for t, item in records.items()
        if clock[0][0] <= t <= clock[-1][0]
    ]
    return _clip_endpoint_votes(native, start, step, uid, votes)


def _portrait_endpoint(records, native, start, step, edge, uid, clock):
    seq = _portrait_votes(records, native, start, step, uid, clock)
    # Prefer an isolated portrait. Two crowd reads must describe the same members.
    groups = defaultdict(list)
    for t, xy in seq:
        groups[tuple(records[t].get("shared_members", ()))].append((t, xy))
    choices = []
    for members, points in groups.items():
        endpoint = _consistent_endpoint(points, edge, step < 0)
        if endpoint:
            items = [
                dict(video_ms=t, **records[t])
                for t in (endpoint["video_ms"], endpoint["supporting_ms"])
            ]
            endpoint["portrait_reads"] = items
            if members:
                endpoint.update(
                    shared_members=list(members),
                    region_radius=max(q["region_radius"] for q in items),
                )
            choices.append(endpoint)
    return min(
        choices,
        key=lambda p: (bool(p.get("shared_members")), abs(p["video_ms"] - edge)),
        default=None,
    )


def _attach_gap(
    native,
    begin,
    end,
    left,
    right,
    votes,
    clock,
    surface,
    prior=None,
    clock_prefix=(),
    model_votes=None,
):
    report = dict(first_ms=left, return_ms=right, round_clock=clock, players={})
    verified_start = clock[0][0]
    if clock_prefix:
        report["clock_prefix"] = clock_prefix
        verified_start = clock_prefix[0]["video_ms"]
    gap_states = defaultdict(list)
    for f in native[begin:end]:
        for state in f["players"]:
            gap_states[state["player_uid"]].append((f["video_ms"], state))
    for p in native[end]["players"]:
        uid = p["player_uid"]
        previous = (
            next(
                (s for s in native[begin - 1]["players"] if s["player_uid"] == uid),
                {},
            )
            if begin
            else {}
        )
        boundary_lives = {q.get("life_segment_id") for q in (p, previous)} - {None}
        if (
            len(boundary_lives) > 1
            or previous.get("life_state") == "dead"
            or p["life_state"] == "dead"
            or p.get("verified_displacement")
            or any(
                s["life_state"] == "dead" or s.get("verified_displacement")
                for _, s in gap_states[uid]
            )
        ):
            continue
        past = _clip_endpoint_votes(
            native,
            begin - 1,
            -1,
            uid,
            [z for z in votes[0][uid] if z[0] >= clock[0][0]],
        )
        future = _clip_endpoint_votes(
            native, end, 1, uid, [z for z in votes[1][uid] if z[0] <= clock[-1][0]]
        )
        a = _consistent_endpoint(past, left, True)
        b = _consistent_endpoint(future, right, False)
        if model_votes:
            updated = []
            for side, original, start, step, edge in (
                (0, a, begin - 1, -1, left),
                (1, b, end, 1, right),
            ):
                updated.append(
                    original
                    or _portrait_endpoint(
                        model_votes[side].get(uid, {}),
                        native,
                        start,
                        step,
                        edge,
                        uid,
                        clock,
                    )
                )
            shared = [p for p in updated if p and p.get("shared_members")]
            paired = all(updated) and _curve(*updated, None) is not None
            if (not shared and not all(updated)) or (paired and len(shared) <= 1):
                a, b = updated
        inherited = False
        if (
            b is None
            and a is None
            and p.get("position_source") == "prior_only"
            and p.get("position") is not None
        ):
            # Carry the returning route's explicit prior with whole-map uncertainty.
            # This adds a display hypothesis without creating a detector anchor.
            b = dict(
                video_ms=right, position=p["position"], inherited_method=p["method"]
            )
            inherited = True
        if a is None and b is None:
            continue
        path = _curve(a, b, surface)
        historical = None
        if prior is not None and path is not None and path[1][-1] > 0:
            vertices, arc = path
            shaped = prior.shape(
                vertices, arc / arc[-1], b["video_ms"] - a["video_ms"], surface
            )
            if shaped is not None:
                points, phase, historical = shaped
                path = points, phase
        method = (
            "camera_gap_historical_bridge"
            if historical
            else "camera_gap_bridge"
            if a and b
            else "camera_gap_forward_hold"
            if a
            else "camera_gap_backward_hold"
        )
        shared_endpoint = next(
            (v for v in (a, b) if v and v.get("shared_members")), None
        )
        if shared_endpoint:
            method = "camera_gap_shared_bridge"
        support = dict(before=a, after=b)
        if path is not None:
            rates = []
            for side, endpoint, votes_at_edge, start, step in (
                (0, a, past, begin - 1, -1),
                (1, b, future, end, 1),
            ):
                if endpoint.get("portrait_reads") and not endpoint.get(
                    "shared_members"
                ):
                    records = {
                        t: r
                        for t, r in model_votes[side][uid].items()
                        if not r.get("shared_members")
                    }
                    votes_at_edge = _portrait_votes(
                        records, native, start, step, uid, clock
                    )
                rates.append(bridge_motion.edge(votes_at_edge, endpoint, side == 0))
            fit = bridge_motion.refine(
                path, b["video_ms"] - a["video_ms"], *rates, surface
            )
            if fit:
                path, support["bridge_motion"] = fit
        edge_motion = None
        if not inherited and (a is None or b is None):
            edge_motion = _edge_motion(past if a else future, a or b, bool(a), surface)
            if edge_motion:
                support["edge_motion"] = edge_motion
                method = (
                    "camera_gap_forward_motion" if a else "camera_gap_backward_motion"
                )
        if historical:
            support["historical_route_prior"] = historical
        for time, state in gap_states[uid]:
            if state.get("position") is not None or time < verified_start:
                continue
            value = _estimate(time, a, b, path, edge_motion)
            if value is None:
                continue
            xy, bound = value
            state["camera_gap_estimate"] = dict(
                position=xy,
                position_source="prior_only",
                identity_status="ambiguous",
                method="camera_gap_inherited_prior" if inherited else method,
                conditional_alive=True,
                radius_percent=100.0 if inherited else bound,
                interval_start_ms=left,
            )
            if "bridge_motion" in support:
                state["camera_gap_estimate"]["motion_model"] = support["bridge_motion"][
                    "kind"
                ]
            if shared_endpoint:
                state["camera_gap_estimate"]["identity_candidates"] = shared_endpoint[
                    "shared_members"
                ]
            report["players"][uid] = support
    return report


def apply(routes, bundle, source, evidence, surface, prior=None, camera_models=None):
    native = routes["frames"]
    gaps = list(_gaps(native))
    if not gaps:
        return []
    if find_spec("rapidocr_onnxruntime") is None:
        if camera_models is not None:
            raise ValueError(
                "Camera portrait recovery requires rapidocr_onnxruntime for the round clock"
            )
        return []
    image = map_image(source)
    if image is None:
        return []
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    reg = source["registration"]
    reference = smoke_layout.template(image.stem.lower(), reg, repo=image.parents[3])
    samples, colors = fragments._samples(bundle, source)
    learned = None
    if camera_models is not None:
        palette = _palette(bundle["roster"], colors)
        if palette:
            learned = (
                portraits.CameraPortraits(camera_models),
                bundle["roster"],
                palette,
            )
    radius = round(source["avatar_diameter_px"] / 2)
    bank, _, features, disk = fragments._full_bank(evidence, samples, radius)
    reports = []
    for begin, end in gaps:
        left, right = native[begin]["video_ms"], native[end]["video_ms"]
        clock, votes, model_votes = _read_context(
            source,
            reg,
            reference,
            (bank, features, disk, radius),
            ocr,
            left,
            right,
            learned,
        )
        clock = _verified_window(clock, native[end]["round_uid"], right)
        if not clock:
            continue
        clock_prefix = prefix.recover(ocr, source, left, clock[0])
        _add_registered_anchors(native, begin, end, left, right, votes)
        report = _attach_gap(
            native,
            begin,
            end,
            left,
            right,
            votes,
            clock,
            surface,
            prior,
            clock_prefix,
            model_votes,
        )
        if report["players"]:
            peers.apply(
                report, native[begin:end], routes.get("roster", []), source, surface
            )
            if learned:
                report["camera_portrait_models"] = learned[0].provenance
            reports.append(report)
    return reports
