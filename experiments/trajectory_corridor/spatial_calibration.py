"""Optional native-pixel calibration of visually supported V2 positions."""

from collections import defaultdict
from dataclasses import dataclass
from math import dist, isfinite

from src.team_analysis.minimap import broadcast_projection_version
from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import registered_artwork
from src.vod_enrichment.trajectory_team_paths import valid_point

from .recovery_guards import portrait_evidence, replay_overlap
from .recovery_review import _check_capture
from .spatial_calibration_paths import constrain

SCHEMA = "trajectory-spatial-calibration-v1"
_MAX_BRACKET_MS = 200
_FADE_MS = 200


def _number(v):
    return type(v) in (int, float) and isfinite(v)


def _xy(v):
    return valid_point(v) and all(_number(x) for x in v)


def _digest(s):
    return (
        isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
    )


@dataclass(frozen=True)
class _Layout:
    rect: list
    height: int
    diameter: float

    def native(self, xy):
        return tuple(
            (p + v * self.rect[2] / 100) / self.height for v, p in zip(xy, self.rect)
        )

    def geometry(self):
        return self.native((50, 50)), self.rect[2] / self.height, self.diameter


def _compatible(center, span, geometry):
    origin, width, diameter = geometry
    return (
        all(abs(s / width - 1) <= 0.05 for s in span)
        and dist(origin, center) <= width * diameter / 300
    )


def _layout(raw, route, source):
    """Admit only the square, north-up outline registration in the capture."""
    if not route["frames"]:
        raise ValueError("Empty route")
    _check_capture(raw, route, source, route["frames"][0]["round_uid"])
    reg = source.get("registration") or {}
    recovery = route["provenance"].get("video_recovery") or {}
    recorded = recovery.get("registration") or {}
    if recovery.get("minimap_team_uid") is not None or any(
        key in recorded and recorded[key] != reg.get(key)
        for key in ("overview_sha256", "method", "status")
    ):
        return None
    size = reg.get("native_size")
    rect = reg.get("rect")
    diameter = source.get("avatar_diameter_px")
    score = reg.get("template_score")
    if (
        raw.get("coordinate_space") != "plot_percent"
        or route.get("coordinate_space") != "plot_percent"
        or raw.get("mode") != "video_only"
        or route.get("mode") != "video_only"
        or not _digest(raw["provenance"].get("center_sha256"))
        or not _digest(reg.get("overview_sha256"))
        or reg.get("method") != "outline_template"
        or reg.get("status") != "candidate"
        or not _number(score)
        or not 0.3 <= score <= 1
        or size not in ([1280, 720], [1920, 1080])
        or not all(type(x) is int for x in size)
        or not _number(diameter)
        or raw.get("avatar_diameter_px") != diameter
        or not isinstance(rect, list)
        or len(rect) != 4
        or not all(type(x) is int for x in rect)
    ):
        return None
    x, y, w, h = rect
    if (
        w != h
        or w <= 0
        or min(x, y) < 0
        or max(x, y) + w > size[1]
        or not 0.035 <= diameter / w <= 0.05
    ):
        return None
    expected = [[100 / w, 0, -100 * x / w], [0, 100 / h, -100 * y / h], [0, 0, 1]]
    matrix = reg.get("homography")
    if (
        not matrix
        or len(matrix) != 3
        or any(len(r) != 3 for r in matrix)
        or any(
            not _number(a) or abs(a - b) > 1e-8
            for r, row in zip(matrix, expected)
            for a, b in zip(r, row)
        )
    ):
        return None
    return _Layout(rect, size[1], diameter * 100 / w)


def _target(raw, source, profile, layout):
    name = source["map_name"]
    if profile["schema"] != SCHEMA:
        raise ValueError("Unknown spatial calibration schema")
    model = profile["maps"].get(name)
    if (
        not model
        or profile["center_sha256"] != raw["provenance"]["center_sha256"]
        or model["overview_sha256"] != source["registration"]["overview_sha256"]
        or model["projection"] != broadcast_projection_version(name)
    ):
        return None
    # The effective artwork is expressed in units of native frame height.
    center, span = model["center"], model["span"]
    if (
        len(center) != 2
        or len(span) != 2
        or not all(_number(v) for v in (*center, *span))
    ):
        raise ValueError("Invalid spatial calibration")
    if not _compatible(center, span, layout.geometry()):
        return None
    return center, span


def _clear(p, t, reserved):
    return (
        p.get("identity_status") == "assigned"
        and not protected_player(p)
        and not p.get("identity_conflict")
        and not p.get("rejected_observation_ids")
        and p.get("life_state") in ("alive", "unknown")
        and _xy(p.get("position"))
        and (p["player_uid"], t) not in reserved
    )


@dataclass(frozen=True)
class _Anchor:
    index: int
    uid: str
    segment: int
    clearance: float
    detector_score: float


def _positions(players, t, reserved):
    """Prior reviews supply the actual geometry of neighbors on this frame."""
    return {
        p["player_uid"]: xy
        for p in players
        if p.get("life_state") != "dead"
        and _xy(xy := reserved.get((p["player_uid"], t), p.get("position")))
    }


def _anchors(raw, route, layout, reserved, *, include_crowded=False):
    """Bind evidence by detection ID, ownership, native time and native pixel."""
    indices = {f["video_ms"]: i for i, f in enumerate(route["frames"])}
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    evidence = portrait_evidence(raw)
    seen = set()
    result = {}
    for tick in raw["observations"]:
        t = tick["video_ms"]
        i = indices[t]
        f = route["frames"][i]
        if (
            not valid_minimap_frame(f)
            or not valid_minimap_frame(tick)
            or not valid_minimap_frame(raw["frames"][i])
            or replay_overlap(raw, t, t)
        ):
            continue
        if tick.get("roi_px") != layout.rect or tick.get("segment_id") is None:
            continue
        detections = {}
        for d in tick["detections"]:
            key = d["detection_id"]
            if key in seen:
                raise ValueError("Repeated detection ID")
            seen.add(key)
            detections[key] = d
        players = f["players"]
        native = {q["player_uid"]: q for q in raw["frames"][i]["players"]}
        positions = _positions(players, t, reserved)
        visual = {
            key: d["center_plot"]
            for key, d in detections.items()
            if _xy(d.get("center_plot"))
        }
        # The same player can own a detection in both streams. A competing
        # original claim remains a conflict even if V2 later dropped it.
        owners = defaultdict(set)
        for q in (*players, *native.values()):
            for key in q.get("observation_ids", ()):
                owners[key].add(q["player_uid"])
        for p in players:
            uid = p["player_uid"]
            ids = p.get("observation_ids", ())
            original = native[uid]
            claims = original.get("observation_ids", ())
            if (
                p.get("method") != "v2_track_assignment"
                or p.get("position_source") not in ("observed", "tracked")
                or len(ids) != 1
                or len(owners[ids[0]]) != 1
                or (claims and claims != ids)
                or original.get("life_state") not in ("alive", "unknown")
                or not _clear(p, t, reserved)
            ):
                continue
            pos = p["position"]
            d = detections.get(ids[0])
            if not d or not evidence.allows(t, ids[0], uid):
                continue
            score, px = d.get("detector_score"), d.get("center_px")
            if (
                not _number(score)
                or not 0.5 <= score <= 1
                or d.get("visual_team_uid") not in (None, teams[uid])
                or d.get("center_plot") != pos
                or not px
                or len(px) != 2
                or not all(_number(x) for x in px)
                or dist(px, [x * layout.rect[2] / 100 for x in pos]) > 1e-4
            ):
                continue
            peers = [q for u, q in positions.items() if u != uid]
            peers += [q for key, q in visual.items() if key != ids[0]]
            clearance = (
                min((dist(pos, q) for q in peers), default=100) / layout.diameter
            )
            if include_crowded or clearance >= 0.75:
                result[ids[0]] = _Anchor(i, uid, tick["segment_id"], clearance, score)
    return result


def _supported(times, live, track, native, anchors, reserved, i, diameter):
    p = track[i]
    uid = p["player_uid"]
    if not _clear(p, times[i], reserved):
        return False
    if p.get("method") == "v2_track_assignment":
        ids = p.get("observation_ids", ())
        if len(ids) != 1:
            return False
        a = anchors.get(ids[0])
        return a is not None and a.uid == uid and a.index == i
    ids = p.get("support_ids", ())
    if (
        p.get("method") != "v2_bracket"
        or p.get("position_source") != "interpolated"
        or len(ids) != 2
        or any(k not in anchors for k in ids)
    ):
        return False
    a, b = sorted((anchors[key] for key in ids), key=lambda x: x.index)
    left, right = a.index, b.index
    if (
        a.uid != uid
        or b.uid != uid
        or a.segment != b.segment
        or not left < i < right
        or times[right] - times[left] > _MAX_BRACKET_MS
        or dist(track[left]["position"], track[right]["position"]) > diameter
    ):
        return False
    for k in range(left + 1, right + 1):
        if not live[k] or not _clear(track[k], times[k], reserved):
            return False
        for stream in (track, native):
            q = stream[k]
            if (
                q.get("life_state") not in ("alive", "unknown")
                or q.get("break_before")
                or q.get("boundary_reason")
                or q.get("life_segment_id") != stream[left].get("life_segment_id")
            ):
                return False
    alpha = (times[i] - times[left]) / (times[right] - times[left])
    interpolation = [
        x + alpha * (y - x)
        for x, y in zip(track[left]["position"], track[right]["position"])
    ]
    return dist(interpolation, p["position"]) < 1e-5


def _fade(times, weights):
    # Ramp in and out on native PTS. A rejected slot always stays at zero.
    for i in range(1, len(times)):
        weights[i] = min(
            weights[i], weights[i - 1] + (times[i] - times[i - 1]) / _FADE_MS
        )
    for i in range(len(times) - 2, -1, -1):
        weights[i] = min(
            weights[i], weights[i + 1] + (times[i + 1] - times[i]) / _FADE_MS
        )


def _reserved(previous):
    if previous is None:
        return {}
    return {
        (window["player_uid"], p["video_ms"]): p.get("position")
        for window in previous["accepted"]
        for p in window["points"]
    }


def _fixed(raw, route, previous):
    """Keep raw and reviewed commitments as immovable route boundaries."""
    fixed = _reserved(previous)
    for cell in (previous or {}).get("invalidated_positions", ()):
        key = cell["player_uid"], cell["video_ms"]
        if key in fixed:
            raise ValueError("Cannot invalidate a reviewed position")
        fixed[key] = None
    roster = {p["player_uid"] for p in route["roster"]}
    for native, frame in zip(raw["frames"], route["frames"], strict=True):
        if (
            len(native["players"]) != len(roster)
            or {p["player_uid"] for p in native["players"]} != roster
        ):
            raise ValueError("Inconsistent native roster")
        protected = {
            p["player_uid"]
            for p in native["players"]
            if protected_player(p)
            or p.get("identity_conflict")
            or p.get("rejected_observation_ids")
        }
        if protected:
            for p in frame["players"]:
                if p["player_uid"] in protected:
                    fixed.setdefault(
                        (p["player_uid"], frame["video_ms"]), p.get("position")
                    )
    return fixed


def _detector_boundaries(raw):
    """Don't carry filter support across a change in detector segment."""
    blocked, previous = set(), None
    for tick in raw["observations"]:
        segment = tick.get("segment_id")
        if segment is None or (previous is not None and previous != segment):
            blocked.add(tick["video_ms"])
        previous = segment
    return blocked


def _stabilized(
    times, live, track, native, anchors, reserved, boundaries, layout, target
):
    from .motion_calibration import stabilize_track

    xy, available, assigned, measured, isolated, breaks = [], [], [], [], [], []
    for i, (t, p, q) in enumerate(zip(times, track, native)):
        u = p["player_uid"]
        pos = p.get("position")
        ids = p.get("observation_ids", ())
        anchor = anchors.get(ids[0]) if len(ids) == 1 else None
        owned = bool(anchor and anchor.index == i and anchor.uid == u)
        ok = (
            live[i]
            and (u, t) not in reserved
            and _xy(pos)
            and not protected_player(p)
            and not p.get("identity_conflict")
            and not p.get("rejected_observation_ids")
            and p.get("life_state") in ("alive", "unknown")
            and q.get("life_state") in ("alive", "unknown")
            and p.get("identity_status") in ("assigned", "ambiguous")
            and (
                owned
                or (
                    not ids
                    and not q.get("observation_ids")
                    and p.get("method") != "v2_track_assignment"
                )
            )
        )
        xy.append(pos if ok else [0, 0])
        available.append(ok)
        assigned.append(ok and p["identity_status"] == "assigned")
        measured.append(ok and owned)
        isolated.append(ok and owned and anchor.clearance >= 0.75)
        breaks.append(
            t in boundaries
            or any(
                row.get("break_before")
                or row.get("boundary_reason")
                or (
                    i
                    and row.get("life_segment_id")
                    != stream[i - 1].get("life_segment_id")
                )
                for row, stream in ((p, track), (q, native))
            )
        )
    center, span = target
    scale = [layout.rect[2] / layout.height / s for s in span]
    offset = [
        50 + 100 * (x - c) / s for x, c, s in zip(layout.native((0, 0)), center, span)
    ]
    return stabilize_track(
        times, xy, available, assigned, measured, isolated, breaks, scale, offset
    )


def _isolated(times, live, track, native, anchors, reserved, layout, target, positions):
    center, span = target
    for i, valid in enumerate(live):
        if not valid or not _supported(
            times, live, track, native, anchors, reserved, i, layout.diameter
        ):
            continue
        pos = track[i]["position"]
        if any(
            dist(pos, other) < 0.75 * layout.diameter
            for u, other in positions[i].items()
            if u != track[i]["player_uid"]
        ):
            continue
        yield (
            i,
            [
                50 + 100 * (x - c) / s
                for x, c, s in zip(layout.native(pos), center, span)
            ],
        )


def _frame_support(raw, route, layout, *, stabilize):
    """Keep the native slot mask separate from valid filter support."""
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    invalid = {
        tick["video_ms"]
        for tick in raw["observations"]
        if not valid_minimap_frame(tick)
        or tick.get("roi_px") != layout.rect
        or (stabilize and tick.get("segment_id") is None)
    }
    route_live = [valid_minimap_frame(f) for f in frames]
    live = [
        ok
        and t not in invalid
        and valid_minimap_frame(raw["frames"][i])
        and not replay_overlap(raw, times[max(0, i - 1)], t)
        for i, (ok, t) in enumerate(zip(route_live, times))
    ]
    return route_live, live


def calibrate(raw, route, source, profile, *, previous=None, stabilize=False):
    """Return calibrated (player_uid, video_ms) positions without mutating V2.

    Pass the existing recovery review as previous to reserve all accepted
    positions. Omitting it means the caller is evaluating the original V2 route.
    Set stabilize to use time-decayed registration and bounded local motion fits.
    """
    layout = _layout(raw, route, source)
    if not layout or not (target := _target(raw, source, profile, layout)):
        return {}
    surface = registered_artwork(source)
    if surface is None:
        return {}
    reserved = _fixed(raw, route, previous)
    anchors = _anchors(raw, route, layout, reserved, include_crowded=stabilize)
    boundaries = _detector_boundaries(raw) if stabilize else set()
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    route_live, live = _frame_support(raw, route, layout, stabilize=stabilize)
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    originals = [{p["player_uid"]: p for p in f["players"]} for f in raw["frames"]]
    # A teammate can cross between the two detector ticks or be present
    # only in a later recovery review. Check the output frame as well.
    positions = [_positions(f["players"], t, reserved) for t, f in zip(times, frames)]
    result = {}
    for uid in rows[0]:
        track = [row[uid] for row in rows]
        native = [row[uid] for row in originals]
        corrections = {}
        weights = [0.0] * len(frames)
        if stabilize:
            candidates = _stabilized(
                times,
                live,
                track,
                native,
                anchors,
                reserved,
                boundaries,
                layout,
                target,
            ).items()
        else:
            candidates = _isolated(
                times, live, track, native, anchors, reserved, layout, target, positions
            )
        for i, xy in candidates:
            pos = track[i]["position"]
            if (
                _xy(xy)
                and dist(xy, pos) <= 0.4 * layout.diameter
                and surface.distance_at(xy) <= 0.55
            ):
                corrections[i] = xy
                weights[i] = 1.0
        _fade(times, weights)
        # A live route frame may have only a casualty marker, with no
        # registered detector crop. Keep it fixed as a path boundary.
        original = [
            row.get(uid) if valid else None for row, valid in zip(positions, route_live)
        ]
        limited = constrain(
            surface, times, track, original, corrections, weights, _FADE_MS
        )
        for i, xy in limited.items():
            result[uid, times[i]] = xy
    return result
