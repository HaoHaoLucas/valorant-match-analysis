"""Verify a disputed mirror or duplicate against the standard observer HUD.

The sidebar identifies the spectated roster slot. A neutral minimap outline
locates that player only with repeated, same-segment portrait confirmation.
Existing explicit POV evidence is authoritative.
"""

from bisect import bisect_left, bisect_right
from math import dist, isfinite

import cv2
import numpy as np

from .media_digest import media_sha256
from .rings import text_mask
from .trajectory_focus_windows import available, focus_windows, requests
from .trajectory_observer_index import ObserverIndex, _allowed, _is_native
from .trajectory_selected_marker import (
    _POLAR_X,
    _POLAR_Y,
    _wedge_shape,
    bind_selected_marker,
)
from .trajectory_visual_trials import transform


def _templates(source):
    """This profile has fixed card rows; never scale a shifted or compact layout."""
    roster = source.get("roster", ())
    names = source.get("name_templates", ())
    if (
        source.get("hud_card_profile", "standard") != "standard"
        or len(roster) != 10
        or len(names) != 10
        or len({p.get("player_uid") for p in roster}) != 10
    ):
        return {}
    masks = {}
    for i, (name, p) in enumerate(zip(names, roster, strict=True)):
        rect = [83 if i < 5 else 1670, 556 + 106 * (i % 5), 150 if i < 5 else 166, 28]
        if name.get("rect") != rect or name.get("shape") != rect[2:][::-1]:
            return {}
        indexes = name.get("white_pixels", ())
        if len(indexes) < 35 or not all(
            isinstance(j, int) and 0 <= j < rect[2] * rect[3] for j in indexes
        ):
            return {}
        ref = np.zeros(name["shape"], np.uint8)
        ref.flat[indexes] = 1
        if ref.sum() < 35:
            return {}
        masks[p["player_uid"]] = (rect, ref)
    return masks


def _selected_card(image, masks):
    if image.shape != (1080, 1920, 3):
        return None
    selected = []
    for uid, (rect, ref) in masks.items():
        left = rect[0] < 960
        x = 78 if left else 1600
        y = rect[1] - 6
        # Both gold borders must stand out against their own card interior.
        rows = image[[y, y + 89, y + 3, y + 86], x : x + 240].astype(np.int16)
        rim = rows[:2]
        blue, green, red = rim.transpose(2, 0, 1)
        gold = (
            (blue >= 111)
            & (green > 155)
            & (red > 165)
            & (green - blue >= 10)
            & (red - blue >= 17)
            & (abs(green - red) < 45)
        )
        edge = gold & (rim.min(axis=2) - rows[2:].min(axis=2) > 62)
        coverage = float(edge.mean(axis=1).min())
        if coverage >= 0.50:
            selected.append((uid, rect, ref, coverage))
    if len(selected) != 1 or selected[0][3] < 0.70:
        return None
    uid, rect, ref, coverage = selected[0]
    visible = text_mask(image, rect)
    overlap = int((visible & ref).sum())
    recall = overlap / max(int(ref.sum()), 1)
    precision = overlap / max(int(visible.sum()), 1)
    if overlap < 35 or not (
        (recall > 0.65 and precision > 0.50) or (recall > 0.88 and precision > 0.40)
    ):
        return None
    # A name may move to a neighboring slot after a HUD reorder. Compare the
    # pixels at this slot to all templates of that side, including close spellings.
    similarity = 2 * overlap / (int(ref.sum()) + int(visible.sum()))
    if any(
        other != uid
        and alt.shape == ref.shape
        and 2 * int((visible & alt).sum()) / (int(alt.sum()) + int(visible.sum()))
        >= similarity - 0.025
        for other, (_, alt) in masks.items()
    ):
        return None
    return dict(
        player_uid=uid,
        border_fraction=round(coverage, 3),
        name_recall=round(recall, 3),
        name_precision=round(precision, 3),
    )


def _outline(roi, point, diameter):
    """Score a plain selection ring separately from the directional wedge."""
    x, y = point
    height, width = roi.shape[:2]
    if (
        not isfinite(x)
        or not isfinite(y)
        or min(x, y, width - 1 - x, height - 1 - y) < 1.1 * diameter
    ):
        return None
    pixels = cv2.remap(
        roi, x + _POLAR_X * diameter, y + _POLAR_Y * diameter, cv2.INTER_LINEAR
    ).astype(np.float32)
    low = pixels.min(axis=2)
    white = low - 0.6 * (pixels.max(axis=2) - low)
    rim = white[7:13].max(axis=0)
    contrast = rim - np.maximum(white[15:22].mean(axis=0), white[1:6].mean(axis=0))
    fraction = float(((rim >= 135) & (contrast >= 19)).mean())
    brightness = float(np.median(rim))
    delta = float(np.median(contrast))
    if fraction < 0.31 or brightness < 120 or delta < 12:
        return None
    return dict(
        ring_fraction=round(fraction, 3),
        brightness=round(brightness, 2),
        contrast=round(delta, 2),
        strong=fraction >= 0.45 and brightness >= 130 and delta >= 18,
    )


def _isolated_flare(scene, t, uid, members, selected, rival):
    """A background flare disappears while the chosen portrait stays put on both sides."""
    oid = rival["detection_id"]
    if (
        not _is_native(rival)
        or scene.owners.get(oid)
        or any(
            k in rival
            for k in (
                "mirror_candidate",
                "lookback_evidence",
                "native_portrait_evidence",
                "named_pov_evidence",
                "shared_uids",
                "pov_uids",
                "reappearance",
                "casualty_evidence",
                "native_arc_evidence",
            )
        )
        or not 0 <= rival.get("detector_score", 1) < 0.60
        or not all(
            isinstance(rival.get(k), dict)
            and rival[k]
            and all(0 <= p < 0.01 for p in rival[k].values())
            for k in ("identity_scores", "visual_identity_scores")
        )
    ):
        return False
    i = bisect_left(scene.ot, t)
    if i == 0 or i + 1 >= len(scene.ot):
        return False
    diameter = scene.raw["avatar_diameter_px"]

    def at(stamp, det):
        return dict(player_uid=uid, video_ms=stamp, detection_id=det["detection_id"])

    for j in (i - 1, i, i + 1):
        s = scene.ot[j]
        tick = scene.obs[s]
        if abs(s - t) > 120 or any(
            not d.get("center_px")
            or dist(d["center_px"], rival["center_px"]) <= diameter
            for d in tick["detections"]
            if d is not rival
        ):
            return False
        if j == i:
            continue
        matches = [
            d
            for d in tick["detections"]
            if _is_native(d)
            and _allowed(scene, uid, d["detection_id"])
            and 0.6 <= d.get("detector_score", 0) <= 1
            and 0.8
            <= sum(d.get("visual_identity_scores", {}).get(u, 0) for u in members)
            <= 1.00001
            and dist(d["center_px"], selected["center_px"]) <= diameter / 2
        ]
        if len(matches) != 1:
            return False
        a, b = at(t, selected), at(s, matches[0])
        if not (_connected(scene, a, b) if t < s else _connected(scene, b, a)):
            return False
    return True


def _read_tick(scene, t, groups, image, card, *, roi=None):
    if not card or card["player_uid"] not in groups:
        return None
    uid = card["player_uid"]
    peers = groups[uid]
    p = scene.player(t, uid)
    if p.get("life_state") not in ("alive", "unknown"):
        return None
    reg = scene.src["registration"]
    x, y, w, h = reg["rect"]
    if roi is None:
        roi = image[y : y + h, x : x + w]
    candidates = []
    for d in scene.obs[t]["detections"]:
        scores = d.get("visual_identity_scores", {})
        vote = sum(scores.get(u, 0) for u in peers)
        if vote < 0.50 or not d.get("center_px"):
            continue
        cue = _outline(roi, d["center_px"], scene.raw["avatar_diameter_px"])
        if cue:
            candidates.append((d, vote, cue))
    if len(candidates) != 1:
        return None
    d, vote, cue = candidates[0]
    diameter = scene.raw["avatar_diameter_px"]
    ignored = []
    for other in scene.obs[t]["detections"]:
        if other is d:
            continue
        center = other.get("center_px")
        if not center or dist(d["center_px"], center) < diameter / 2:
            return None
        # A single directional wedge always vetoes, regardless of classifier confidence.
        shape = _wedge_shape(roi, center, diameter)
        if shape:
            if (
                shape != "multiple"
                or not cue["strong"]
                or not _isolated_flare(scene, t, uid, peers, d, other)
            ):
                return None
            ignored.append(other["detection_id"])
            continue
        if max(other["visual_identity_scores"].values(), default=0) < 0.35:
            continue
        rival = _outline(roi, center, diameter)
        if (
            rival
            and rival["strong"]
            and rival["brightness"] >= cue["brightness"] - 3
            and (
                (
                    rival["ring_fraction"] >= cue["ring_fraction"] - 0.12
                    and rival["contrast"] >= 0.75 * cue["contrast"]
                )
                or rival["brightness"] >= cue["brightness"] + 20
            )
        ):
            return None
    oid = d["detection_id"]
    if (
        not 0.8 <= vote <= 1.00001
        or not 0.60 <= d.get("detector_score", 0) <= 1
        or not _is_native(d)
        or d.get("shared_uids")
        or d.get("native_portrait_evidence")
        or not _allowed(scene, uid, oid)
        or not dist(transform(d["center_px"], reg), d["center_plot"]) <= 0.01
    ):
        return None
    # Demand a real contradiction. Legitimate close encounters are common.
    conflict = any(u != uid and u in scene.owners[oid] for u in peers)
    if len(peers) == 1:
        conflict = bool(p.get("position") and dist(p["position"], d["center_plot"]) > 3)
    if ignored:
        cue["background_wedges"] = ignored
    return dict(card, **cue, video_ms=t, detection_id=oid, disputed=conflict)


def _read(scene, planned, masks):
    from .trajectory_replay_pixels import active as replay_pixels

    path = scene.src["media_path"]
    if media_sha256(path) != scene.src["media_sha256"]:
        raise ValueError("Focus evidence requires the pinned observer video")
    times = list(planned)
    readings = []
    if (pixels := replay_pixels(path)) is not None:
        if pixels.binding["native_size"] != [1920, 1080]:
            return []
        section = 0
        for t, roi in pixels.crops(scene.src["registration"]["rect"], times):
            hit = _read_tick(scene, t, planned[t], None, pixels.focus_card(t), roi=roi)
            if hit:
                readings.append(dict(hit, section=section))
            else:
                section += 1
        return readings
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        scale = 1000.0 * float(stream.time_base)
        video.seek(max(0, int(times[0] / scale) - 1), stream=stream, backward=True)
        i = 0
        section = 0
        previous = None
        for f in video.decode(stream):
            if f.pts is None:
                continue
            pts = f.pts * scale
            if previous is not None and pts <= previous:
                return []
            previous = pts
            while i < len(times) and pts > times[i] + 0.001:
                section += 1
                i += 1
            if i == len(times):
                break
            t = times[i]
            if abs(pts - t) > 0.001:
                continue
            if (f.width, f.height) != (1920, 1080):
                return []
            image = f.to_ndarray(format="bgr24")
            card = _selected_card(image, masks)
            hit = _read_tick(scene, t, planned[t], image, card)
            if hit:
                readings.append(dict(hit, section=section))
            else:
                # A missing or conflicting cue cannot join two shorter runs.
                section += 1
            # Decode one more timestamp (or EOF) to reject a duplicate final PTS.
            i += 1
    return readings


def _connected(scene, a, b):
    uid = a["player_uid"]
    t0 = a["video_ms"]
    t1 = b["video_ms"]
    if (
        uid != b["player_uid"]
        or a.get("section") != b.get("section")
        or not 0 < t1 - t0 <= 350
    ):
        return False
    segment = scene.obs[t0].get("segment_id")
    if segment is None or scene.obs[t1].get("segment_id") != segment:
        return False
    pa = scene.dets[a["detection_id"]][1]["center_plot"]
    pb = scene.dets[b["detection_id"]][1]["center_plot"]
    if dist(pa, pb) > 3:
        return False
    life = scene.player(t0, uid)
    raw_life = None
    previous = t0
    for t in scene.times[scene.index[t0] : scene.index[t1] + 1]:
        o = scene.obs.get(t)
        p = scene.player(t, uid)
        if (
            not available(scene, t)
            or t - previous > 120
            or (o and (o.get("segment_id") != segment or t0 < t < t1))
            or (uid, t) in scene.barriers
            or "life_segment_id" not in p
            or p.get("life_state") != life.get("life_state")
            or p.get("life_state") == "unknown"
            and p.get("conditional_alive") is False
            or p.get("life_segment_id") != life.get("life_segment_id")
            or p.get("life_state") not in ("alive", "unknown")
            or p.get("verified_life_return")
            or p.get("verified_displacement")
            or p.get("provenance", {}).get("human_confirmed")
        ):
            return False
        native = next(
            row
            for row in scene.raw["frames"][scene.index[t]]["players"]
            if row["player_uid"] == uid
        )
        if (
            native.get("life_state") not in ("alive", "unknown")
            or "life_segment_id" not in native
            or native.get("verified_life_return")
            or native.get("verified_displacement")
            or native.get("life_state") == "unknown"
            and native.get("conditional_alive") is False
        ):
            return False
        key = (native["life_state"], native["life_segment_id"])
        if raw_life is not None and raw_life != key:
            return False
        raw_life = key
        previous = t
    return True


def _confirmed(scene, readings):
    """Local, independent support and a sustained disagreement are both required."""
    runs = []
    for hit in readings:
        if not runs or not _connected(scene, runs[-1][-1], hit):
            runs.append([])
        runs[-1].append(hit)
    for run in runs:
        strong = [hit for hit in run if hit["strong"]]
        if (
            len(strong) < 5
            or strong[-1]["video_ms"] - strong[0]["video_ms"] < 250
            or sum(hit["disputed"] for hit in strong) < 3
        ):
            continue
        stamps = [h["video_ms"] for h in strong]
        for hit in run:
            t = hit["video_ms"]
            pt = scene.dets[hit["detection_id"]][1]["center_plot"]
            supports = [
                h["video_ms"]
                for h in strong[
                    bisect_left(stamps, t - 350) : bisect_right(stamps, t + 350)
                ]
                if h["video_ms"] != t
                and dist(pt, scene.dets[h["detection_id"]][1]["center_plot"]) < 3
            ]
            if len(supports) >= 2 and (hit["strong"] or supports[0] < t < supports[-1]):
                if not hit["strong"]:
                    k = bisect_left(supports, t)
                    supports = supports[k - 1 : k + 1]
                yield dict(
                    hit,
                    corroborating_ms=min(supports, key=lambda s: abs(s - t)),
                    supporting_times=sorted(supports, key=lambda s: abs(s - t))[:2],
                )


def _bind(scene, hit):
    uid = hit["player_uid"]
    tick = scene.obs[hit["video_ms"]]
    tick["pov_nameplate"] = dict(
        player_uid=uid,
        corroborating_ms=hit["corroborating_ms"],
        method="observer_focus",
    )
    marker = scene.dets[hit["detection_id"]][1]
    marker["named_pov_evidence"] = dict(hit, method="observer_focus")
    bind_selected_marker(tick["detections"], marker, uid, scene.teams[uid])


def verify_focus(raw, baseline, source):
    """Only change the working observation copy, before constructing any tracks."""
    report = dict(windows=[], requested_ticks=0, readings=0, bindings=[])
    digest = raw.get("provenance", {}).get("media_sha256")
    reg = source.get("registration") or {}
    rect = reg.get("rect")
    diameter = raw.get("avatar_diameter_px")
    if (
        not baseline
        or not digest
        or source.get("media_sha256") != digest
        or not source.get("media_path")
        or not source.get("map_id")
        or source["map_id"] != raw.get("map_uid")
        or not isinstance(diameter, (float, int))
        or not 12 <= diameter <= 40
        or source.get("avatar_diameter_px") != diameter
        or source.get("roster") != raw.get("roster")
        or any(not p.get("agent") for p in raw["roster"])
        or raw.get("minimap_team_uid") is not None
        or baseline.get("minimap_team_uid") is not None
        or source.get("minimap_team_uid") is not None
        or not reg.get("homography")
        or not rect
        or len(rect) != 4
        or not all(isinstance(v, int) for v in rect)
        or rect[2] != rect[3]
        or not 0 <= rect[0] < rect[0] + rect[2] <= 1920
        or not 0 <= rect[1] < rect[1] + rect[3] <= 1080
    ):
        return report
    masks = _templates(source)
    if not masks:
        return report
    scene = ObserverIndex(raw, baseline, source)
    windows = focus_windows(scene)
    if not windows:
        return report
    planned = requests(scene, windows)
    report.update(windows=windows, requested_ticks=len(planned))
    if not planned:
        return report
    readings = _read(scene, planned, masks)
    accepted = list(_confirmed(scene, readings))
    for hit in accepted:
        _bind(scene, hit)
    report.update(readings=len(readings), bindings=accepted)
    return report
