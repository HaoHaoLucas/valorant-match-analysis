"""Build masked identity supervision from a trusted banner alignment and native video."""

from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from src.team_analysis.minimap import rib_to_broadcast_plot
from src.vod_enrichment.agent_names import agent_key
from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.media_digest import media_sha256
from src.vod_enrichment.occlusion_supervision import frame_supervision, independent_team_colors
from src.vod_enrichment.trajectory_clock import MAX_ANCHOR_RESIDUAL_MS, RoundClock, _finite
from src.vod_enrichment.trajectory_compact_identity import native_square_crop
from src.vod_enrichment.trajectory_reconstruction import round_source

from .banner_snapshots import check_frozen_route, snapshot_windows


def _check_capture(raw, route, replay, alignment, mid, config_path, media_path):
    check_frozen_route(route, alignment["routes_sha256"])
    data = Path(config_path).read_bytes()
    origin = raw["provenance"]
    if hashlib.sha256(data).hexdigest() != origin["upstream"]["config_sha256"]:
        raise ValueError("Config does not match the original capture")
    config = json.loads(data)["sources"].get(mid)
    rid = alignment["round_uid"]
    if not config or not rid.startswith(mid + "-r"):
        raise ValueError("Unmatched replay, round or config")
    number = int(rid.rpartition("-r")[2])
    config = round_source(config, number)
    if any(data.get("minimap_team_uid") is not None for data in (raw, route, config)):
        raise ValueError("Identity supervision requires a full observer minimap")
    if (
        raw["mode"] != "video_only"
        or mid != raw["map_uid"] or config["map_id"] != mid or config["map_name"] != replay["map"]
        or route["provenance"]["upstream"] != origin or origin["matched_replay_positions_used"] is not False
        or any(raw[k] != route[k] for k in ("map_uid", "asset_id", "roster"))
        or config["roster"] != raw["roster"] or config["avatar_diameter_px"] != raw["avatar_diameter_px"]
        or not all(f["round_uid"] == rid for rows in (route["frames"], raw["frames"], raw["observations"]) for f in rows)
    ):
        raise ValueError("Unmatched replay, round or config")
    media = Path(media_path or config["media_path"])
    if not (media_sha256(media) == config["media_sha256"] == alignment["media_sha256"] == origin["media_sha256"]):
        raise ValueError("Unmatched native video")
    (rnd,) = (r for r in replay["rounds"] if r["roundNum"] == number)
    roster = {p["player_uid"].rsplit("-", 1)[-1]: p for p in raw["roster"]}
    if (len(roster) != len(raw["roster"]) or set(roster) != set(replay["roster"])
            or any(p["player_uid"] != f"{mid}-{pid}" or p["team_uid"] != replay["roster"][pid]["team"]
                   or agent_key(p["agent"].casefold()) != agent_key(replay["agents"][pid].casefold())
                   for pid, p in roster.items())):
        raise ValueError("Inconsistent RIB roster")
    return config, media, rnd, roster


def _windows(raw, route, rnd, alignment):
    sync, audit = alignment["sync"], alignment["audit"]
    kills = [e["t"] for e in rnd["events"] if e["type"] == "kill"]
    if (not sync or audit["reason"] is not None or alignment["timer"]["reason"] is not None
            or any(type(sync[k]) is not int or sync[k] != audit[k] for k in ("inliers", "pairs"))
            or not 2 <= sync["inliers"] <= sync["pairs"] <= len(kills)
            or not sync["first"] < sync["last"] or not {sync["first"], sync["last"]} <= set(kills)
            or sync["offset"] != RoundClock(audit["feed_offset_ms"], sync["first"], sync["last"],
                                             audit["latency_ms"]).offset
            or not 0 <= _finite(audit["max_residual_ms"]) <= MAX_ANCHOR_RESIDUAL_MS):
        raise ValueError("Unverified banner clock or anchors")
    expected = list(snapshot_windows(route["frames"], rnd, sync, alignment["shift_ms"], raw=raw))
    for w in expected:
        if w["bracket_ms"] is not None:
            w["bracket_ms"] = list(w["bracket_ms"])
    # JSON receipts store tuples as lists. Check the original event indices,
    # the effective target, the exact nearest frame and all vetoes together.
    if expected != json.loads(json.dumps(alignment["windows"], allow_nan=False)):
        raise ValueError("Snapshot windows disagree with the original timeline")
    return expected


def _native_images(media, reg, windows):
    """Decode once in presentation order. Never search beyond a hidden frame."""
    import av

    x, y, width, height = reg["rect"]
    w, h = reg["native_size"]
    if not (0 <= x < x + width <= w and 0 <= y < y + height <= h):
        raise ValueError("Registration ROI outside the video")
    first = next((z["bracket_ms"][0] for z in windows if z["view_valid"]), None)
    if first is None:
        yield from (None for _ in windows)
        return
    with av.open(str(media)) as stream:
        track = stream.streams.video[0]
        track.thread_count = 1
        stream.seek(max(0, int(first / 1000 / track.time_base)), stream=track, backward=True)
        frames = stream.decode(track)
        before = current = None
        for window in windows:
            if not window["view_valid"]:
                yield None
                continue
            left, right = window["bracket_ms"]
            while current is None or current[0] < right:
                image = next(frames, None)
                if (image is None or image.pts is None or image.is_corrupt
                        or image.time_base != track.time_base or (image.width, image.height) != (w, h)):
                    raise ValueError("Missing or incompatible native video frame")
                pts = float(image.pts * track.time_base) * 1000
                if current and current[0] >= pts:
                    raise ValueError("Non-increasing native PTS")
                before, current = current, (pts, image)
            if before is None or (before[0], current[0]) != (left, right):
                raise ValueError("Original frame bracket is not consecutive in the video")
            selected = current if window["pts"] == right else before
            yield selected[1].to_ndarray(format="bgr24")[y:y+height, x:x+width].copy()


def _life_timeline(rnd, roster):
    changes = {pid: {} for pid in roster}
    for pid, states in rnd["playerStates"].items():
        for state in states:
            if "alive" in state:
                key = _finite(state["t"])
                value = state["alive"] if type(state["alive"]) is bool else None
                old = changes[pid].get(key, value)
                changes[pid][key] = value if old == value else None
    for event in rnd["events"]:
        if event["type"] == "kill":
            changes[str(event["targetId"])][_finite(event["t"])] = False
    return {pid: sorted(values.items()) for pid, values in changes.items()}


def _same_life(changes, snapshot_ms, frame_ms):
    """Both endpoints and every intervening state must belong to one life."""
    start, end = sorted((snapshot_ms, frame_ms))
    i = bisect_right(changes, start, key=lambda change: change[0])
    j = bisect_right(changes, end, key=lambda change: change[0])
    return i > 0 and all(alive is True for _, alive in changes[i - 1:j])


def _color_support(image, xy, color, cfg):
    """Preserve the isolated 14 px weak-label baseline on its measured layout."""
    crop, meta = native_square_crop(image, xy, avatar_diameter_px=cfg["avatar_diameter_px"],
                                    margin=cfg["crop_margin"], measurement_id=cfg["measurement_id"])
    if not meta["geometry_eligible"]:
        return False
    b, g, r = crop.astype(np.int16).transpose(2, 0, 1)
    red = np.count_nonzero((r - g > 25) & (r - b > 20))
    teal = np.count_nonzero((g - r > 25) & (b - r > 20))
    own, other = (red, teal) if color == "red" else (teal, red)
    return bool(own >= 14 and own >= other + 5 and ((b + g + r) / 3).std() >= 18)


def native_supervision_frames(raw, route, replay, alignment, *, reference_map_id, config_path,
                              t=None, reviews=(), media_path=None):
    """Yield one JSON-compatible result for each aligned action-phase snapshot time.

    Pass the original raw and untreated route, replayData, an accepted
    align_banner_snapshots receipt, the catalog's map ID and the original
    capture config. A relocated video must have the same SHA-256. Optionally
    select one exact round-relative t. Reviews use frame_supervision's format.
    Never treat unknown players, missing detections or withheld slots as negatives.
    """
    config, media, rnd, roster = _check_capture(
        raw, route, replay, alignment, reference_map_id, config_path, media_path
    )
    windows = _windows(raw, route, rnd, alignment)
    if t is not None:
        windows = [row for row in windows if row["t"] == _finite(t)]
        if len(windows) != 1:
            raise ValueError("Unknown snapshot time")
    votes = defaultdict(list)
    for review in reviews:
        votes[_finite(review["pts"])].append(review)
    if not votes.keys() <= {row["pts"] for row in windows if row["view_valid"] and row["strict"]}:
        raise ValueError("Review outside the selected anchored native frames")

    reg = config.get("registration") or {}
    if reg.get("status") not in ("candidate", "reviewed", "independently_checked"):
        raise ValueError("No usable frozen spatial registration")
    matrix = np.asarray(reg["homography"], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Invalid spatial registration matrix")
    inverse = np.linalg.inv(matrix)
    weak = (reg["native_size"] == [1280, 720] and config["avatar_diameter_px"] == 12
            and config["crop_margin"] == 1.1 and config.get("hud_card_profile") == "name_over_hp")
    life = _life_timeline(rnd, roster)
    event_clock = RoundClock.from_sync(alignment["sync"])
    original = {f["video_ms"]: f for f in raw["frames"]}
    observations = {}
    invalid_views = set()
    for obs in raw["observations"]:
        pts = obs["video_ms"]
        if pts not in original:
            raise ValueError("Non-native observation time")
        # A casualty witness can veto a frame even without a registered
        # detector center. Another record at the same PTS cannot undo it.
        if not valid_minimap_frame(obs):
            invalid_views.add(pts)
        if obs.get("roi_px") is None and not any(
            d.get("detector_score") is not None for d in obs["detections"]
        ):
            continue
        if pts in observations or obs.get("roi_px") != reg["rect"]:
            raise ValueError("Ambiguous or non-native observation ROI")
        observations[pts] = obs

    for window, image in zip(windows, _native_images(media, reg, windows), strict=True):
        pts = window["pts"]
        # The phase correction selects a frame for a snapshot. The actual
        # frame's life state is governed by the unshifted event clock.
        frame_ms = event_clock.rib_ms(pts) if pts is not None else None
        obs = observations.get(pts)
        visible = window["view_valid"] and pts not in invalid_views
        colors, method = {}, None
        if visible and raw.get("hud_mapping"):
            colors, method = independent_team_colors(obs or original[pts], raw["hud_mapping"])
        dets = [dict(id=d["detection_id"], x=d["center_px"][0], y=d["center_px"][1])
                for d in (obs or {}).get("detections", ())
                if d.get("center_px") is not None and d.get("detector_score") is not None]
        state = {}
        for pid, changes in life.items():
            i = bisect_right(changes, window["t"], key=lambda change: change[0])
            state[pid] = changes[i-1][1] if i else None
        alive = {pid for pid, value in state.items() if value is True}
        unknown = [pid for pid, value in state.items() if value is None]
        players, excluded = [], []
        for index in window["event_indices"]:
            event = rnd["events"][index]
            pid, pos = str(event["actorId"]), event["pos"]
            if pid not in alive:
                excluded.append(pid)
                continue
            p = roster[pid]
            plot = rib_to_broadcast_plot(pos["x"], pos["y"], replay["bounds"], replay["map"])
            u, v, z = inverse @ [*plot, 1.]
            if z == 0:
                raise ValueError("Snapshot projects to infinity")
            x, y = float(u/z - reg["rect"][0]), float(v/z - reg["rect"][1])
            color = colors.get(p["team_uid"])
            supported = bool(weak and visible and color and 0 <= x < image.shape[1] and 0 <= y < image.shape[0]
                             and _color_support(image, (x, y), color, config))
            players.append(dict(pid=pid, player_uid=p["player_uid"], team=p["team_uid"], agent=p["agent"],
                                event_index=index, pos=pos, x=x, y=y, alive=True, expected_color=color,
                                same_life=frame_ms is not None and _same_life(life[pid], window["t"], frame_ms),
                                pixels=dict(color_support=supported)))
        missing = sorted(alive - {p["pid"] for p in players})
        frame = dict(window, players=players, alive=sorted(alive), missing_alive=missing, unknown_life=unknown,
                     complete=not missing and not unknown, excluded_snapshot_pids=excluded, team_colors=colors,
                     view_valid=visible, has_observation=obs is not None, detections=dets)
        result = frame_supervision(frame, rnd["events"], image, roster=raw["roster"],
                                   avatar_diameter_px=config["avatar_diameter_px"], crop_margin=config["crop_margin"],
                                   measurement_id=config["measurement_id"], reviews=votes.get(pts, ()))
        yield dict(result, round_uid=alignment["round_uid"], media_sha256=alignment["media_sha256"],
                   routes_sha256=alignment["routes_sha256"], config_sha256=raw["provenance"]["upstream"]["config_sha256"],
                   view_valid=visible, registration_status=reg["status"],
                   window=window, roi_sha256=hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None,
                   color_source=method, team_colors=colors, weak_layout_supported=weak,
                   has_observation=obs is not None, missing_alive=missing, unknown_life=unknown,
                   excluded_snapshot_pids=excluded)
