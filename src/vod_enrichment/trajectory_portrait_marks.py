"""Same-round visual counterevidence for proposed native portrait assignments.

The caller owns path selection and all edits. The outputs never create coordinates.
Crops are odd square BGR uint8 patches centred on the *rounded* native detection.
Use the request list to read all required PTS in a single ordered video pass.
"""

from bisect import bisect_right
from collections import defaultdict
from math import ceil, dist, isfinite
import numpy as np

_CENTER = 12
_Y, _X = np.mgrid[-_CENTER : _CENTER + 1, -_CENTER : _CENTER + 1]
_R = np.hypot(_Y, _X)
_FACE = _R <= 6.55
_RIM = (_R >= 7) & (_R <= 11.3)
_INNER = _R <= 8.1
_FY, _FX = np.where(_FACE)
_DY, _DX = np.where(_R <= 2.6)
_FY2 = _FY[None, :] + _DY[:, None] - _CENTER
_FX2 = _FX[None, :] + _DX[:, None] - _CENTER


def _crop(image, diameter):
    """Resample a square inscribed in the available crop, without padding."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[-1] != 3
        or image.dtype != np.uint8
        or image.shape[0] != image.shape[1]
        or not image.shape[0] % 2
        or not isfinite(diameter)
        or not 12 <= diameter <= 40
    ):
        return None
    mid = image.shape[0] // 2
    if mid < _CENTER * diameter / 18:
        return None
    if diameter == 18:
        return image[mid - 12 : mid + 13, mid - 12 : mid + 13].astype(np.float32)
    import cv2

    scale = diameter / 18
    return cv2.remap(
        image,
        (_X * scale + mid).astype(np.float32),
        (_Y * scale + mid).astype(np.float32),
        cv2.INTER_LINEAR,
    ).astype(np.float32)


def _luma(crop):
    return crop[..., 0] * 0.114 + crop[..., 1] * 0.587 + crop[..., 2] * 0.299


def _unit(rows):
    centered = rows - rows.mean(axis=1, keepdims=True)
    return centered / np.maximum(
        np.linalg.norm(centered, axis=1, keepdims=True), 1.0e-4
    )


def make_bank(samples, *, diameter=18):
    """Build an ensemble from independently selected same-round positive detections."""
    ids, faces = [], []
    for oid, image in samples:
        crop = _crop(image, diameter)
        if not oid or oid in ids or crop is None:
            continue
        luma = _luma(crop)[_FACE]
        if luma.std() < 8:
            continue
        ids.append(oid)
        faces.append(luma)
    if len(ids) < 3:
        return None
    vec = _unit(np.stack(faces))
    # A single high-score artefact must not define the appearance of a player.
    agreement = np.median(vec @ vec.T, axis=1)
    order = np.argsort(-agreement, kind="stable")[:24]
    if float(agreement[order[2]]) < 0.20:
        return None
    return dict(diameter=diameter, ids=[ids[i] for i in order], vectors=vec[order])


def _q95(values):
    p = 0.95 * (values.size - 1)
    i = int(p)
    ordered = np.partition(values, (i, i + 1))
    return float(ordered[i] + (p - i) * (ordered[i + 1] - ordered[i]))


def classify_mark(image, bank):
    """Return evidence only for a visual anomaly. A match protects the portrait."""
    if bank is None:
        return None
    crop = _crop(image, bank["diameter"])
    if crop is None:
        return None
    y = _luma(crop)
    b, g, r = crop.transpose(2, 0, 1)
    span = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    rim_color = _q95(span[_RIM])
    if rim_color > 75:
        return None
    rim_light = _q95(y[_RIM])
    if rim_light >= 175:
        return None
    inner_color = _q95(span[_INNER])
    face_light = _q95(y[_FACE])
    face_variation = float(np.hypot((b - y)[_FACE].std(), (r - y)[_FACE].std()))
    if face_variation <= 6 and max(rim_color, inner_color) <= 60:
        kind = "low_chroma_background"
    elif inner_color >= 65 and rim_color <= 0.80 * inner_color and face_light < 145:
        kind = "inner_color_disc"
    else:
        return None
    # Align each positive independently. One good match or a consistent ensemble
    # is sufficient to protect a faint, partially covered or off-centre portrait.
    matches = (_unit(y[_FY2, _FX2]) @ bank["vectors"].T).max(axis=0)
    best, median = float(matches.max()), float(np.median(matches))
    return dict(
        kind=kind,
        counterevidence=best < 0.65 and median < 0.45,
        best_ncc=best,
        median_ncc=median,
        best_id=bank["ids"][int(matches.argmax())],
        rim_color=round(rim_color, 3),
        inner_color=round(inner_color, 3),
        rim_light=round(rim_light, 3),
        face_light=round(face_light, 3),
        face_chroma_sd=round(face_variation, 3),
    )


def _valid(row):
    flags = row.get("validity", {})
    return (
        row.get("view_valid") is True
        and not row.get("cut")
        and not flags.get("cut")
        and not flags.get("broadcast_replay", row.get("broadcast_replay"))
        and flags.get("clock_span_kind", row.get("clock_span_kind")) in (None, "live")
        and flags.get("registration_valid") is not False
        and flags.get("layout_valid") is not False
    )


def _readable(d):
    if any(
        d.get(k)
        for k in (
            "shared_uids",
            "native_arc_evidence",
            "casualty_evidence",
            "lookback_evidence",
            "named_pov_evidence",
            "suppressed_uids",
            "mirror_candidate",
        )
    ):
        return False
    return bool(
        d.get("detection_id")
        and d.get("visual_identity_scores")
        and 0 <= d.get("detector_score", -1) <= 1
    )


def plan_marks(raw, routes, *, source, wanted=None, max_references=32):
    """Return requests grouped by PTS. Pass native detection IDs as wanted.

    None audits every native assignment. An empty set decodes nothing.
    Reference selection uses native pixels' original votes only, never final labels.
    """
    empty = dict(requests=[], references={}, queries=[], diameter=None)
    if any(x.get("minimap_team_uid") is not None for x in (raw, routes, source)):
        return empty
    digest = raw.get("provenance", {}).get("media_sha256")
    if (
        not digest
        or source.get("media_sha256") != digest
        or routes.get("provenance", {}).get("upstream", {}).get("media_sha256")
        != digest
        or raw.get("map_uid") != source.get("map_id")
        or raw.get("map_uid") != routes.get("map_uid")
        or raw.get("asset_id") != routes.get("asset_id")
        or raw["roster"] != routes["roster"]
        or not raw["frames"]
        or len(raw["frames"]) != len(routes["frames"])
    ):
        return empty
    diameter = source.get("avatar_diameter_px")
    rect = source.get("registration", {}).get("rect")
    if (
        not isinstance(diameter, (int, float))
        or not 12 <= diameter <= 40
        or diameter != raw.get("avatar_diameter_px")
        or not rect
        or len(rect) != 4
    ):
        return empty
    rid = raw["frames"][0]["round_uid"]
    roster = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    if not all(roster.values()) or len(roster) != len(raw["roster"]):
        return empty
    selected = None if wanted is None else set(wanted)
    if selected == set() or max_references < 3:
        return empty
    index, barriers = {}, defaultdict(list)
    prev = float("-inf")
    for f, g in zip(raw["frames"], routes["frames"]):
        t = f["video_ms"]
        if (
            t != g["video_ms"]
            or not isfinite(t)
            or t <= prev
            or f["round_uid"] != rid
            or g["round_uid"] != rid
        ):
            return empty
        valid = _valid(f) and _valid(g)
        people = {p["player_uid"]: p for p in g["players"]}
        if set(people) != set(roster):
            return empty
        for uid, state in people.items():
            if (
                not valid
                or t - prev > 250
                or state.get("life_state") == "dead"
                or state.get("verified_life_return")
                or state.get("verified_displacement")
                or state.get("boundary_reason")
                not in (None, "unsupported_prior_reacquisition")
                or (
                    selected is not None
                    and state.get("observation_ids")
                    and not selected.intersection(state["observation_ids"])
                )
            ):
                barriers[uid].append(t)
        if valid:
            index[t] = people
        prev = t

    candidates, boxes, queries = defaultdict(list), {}, []
    prev = float("-inf")
    for o in raw["observations"]:
        t = o["video_ms"]
        if t <= prev or o.get("round_uid", rid) != rid:
            return empty
        prev = t
        if t not in index or not _valid(o) or o.get("roi_px", rect) != rect:
            continue
        assigned = defaultdict(list)
        for uid, p in index[t].items():
            ids = p.get("observation_ids", ())
            if (
                len(ids) == 1
                and p.get("position_source") in ("observed", "tracked")
                and p.get("life_state") != "dead"
                and not p.get("verified_displacement")
                and not p.get("verified_life_return")
                and not p.get("identity_conflict")
            ):
                assigned[ids[0]].append(uid)
        for d in o["detections"]:
            if not _readable(d):
                continue
            did, xy = d["detection_id"], d.get("center_px")
            if did in boxes:
                return empty
            if (
                not xy
                or len(xy) != 2
                or any(not isfinite(v) or v < 0 or v >= n for v, n in zip(xy, rect[2:]))
            ):
                continue
            boxes[did] = dict(detection_id=did, center_px=list(xy), video_ms=t)
            if len(assigned[did]) == 1 and (selected is None or did in selected):
                uid = assigned[did][0]
                state = index[t][uid]
                queries.append(
                    dict(
                        player_uid=uid,
                        detection_id=did,
                        video_ms=t,
                        center_px=list(xy),
                        segment=bisect_right(barriers[uid], t),
                        life_segment_id=state.get("life_segment_id"),
                    )
                )
            votes = d["visual_identity_scores"]
            uid = max(votes, key=votes.get)
            if (
                uid not in roster
                or roster[uid] != d.get("visual_team_uid")
                or index[t][uid].get("life_state") == "dead"
                or votes[uid] < 0.94
                or d["detector_score"] < 0.85
                or any(
                    e is not d
                    and e.get("center_px")
                    and dist(xy, e["center_px"]) < diameter * 0.84
                    for e in o["detections"]
                )
            ):
                continue
            candidates[uid].append((votes[uid] * d["detector_score"], t, did))

    refs = {}
    for uid in sorted({q["player_uid"] for q in queries}):
        picked = []
        for _, t, did in sorted(candidates[uid], key=lambda v: (-v[0], v[1], v[2])):
            if not any(abs(t - other) < 400 for other, _ in picked):
                picked.append((t, did))
                if len(picked) == max_references:
                    break
        if len(picked) >= 3:
            refs[uid] = [did for _, did in picked]
    queries = [q for q in queries if q["player_uid"] in refs]
    ids = {q["detection_id"] for q in queries} | {d for v in refs.values() for d in v}
    grouped = defaultdict(list)
    for did in sorted(ids):
        box = boxes[did]
        grouped[box["video_ms"]].append(box)
    requests = [dict(video_ms=t, boxes=grouped[t]) for t in sorted(grouped)]
    return dict(
        requests=requests,
        references=refs,
        queries=queries,
        diameter=diameter,
        rect=list(rect),
        round_uid=rid,
        media_sha256=digest,
    )


def assess_marks(plan, crops):
    """crops maps a native detection ID to its BGR crop. Missing evidence abstains."""
    banks = {
        uid: make_bank(
            [(did, crops.get(did)) for did in ids], diameter=plan["diameter"]
        )
        for uid, ids in plan["references"].items()
    }
    evidence, groups, by_player = [], [], defaultdict(list)
    for q in plan["queries"]:
        uid, did = q["player_uid"], q["detection_id"]
        bank = banks[uid]
        verdict = classify_mark(crops.get(did), bank)
        if verdict:
            evidence.append(dict(q, **verdict))
        by_player[uid].append(
            dict(q, **verdict) if verdict and verdict["counterevidence"] else None
        )
    for uid, rows in by_player.items():
        run = []
        for e in rows + [None]:
            if run and (
                e is None
                or e["kind"] != run[-1]["kind"]
                or e["segment"] != run[-1]["segment"]
                or e["life_segment_id"] != run[-1]["life_segment_id"]
                or not 0 < e["video_ms"] - run[-1]["video_ms"] <= 220
                or dist(e["center_px"], run[-1]["center_px"]) > 0.75 * plan["diameter"]
            ):
                if len(run) >= 3 and run[-1]["video_ms"] - run[0]["video_ms"] >= 120:
                    groups.append(
                        dict(
                            player_uid=uid,
                            kind=run[0]["kind"],
                            start_ms=run[0]["video_ms"],
                            end_ms=run[-1]["video_ms"],
                            detection_ids=[v["detection_id"] for v in run],
                            reference_ids=banks[uid]["ids"],
                        )
                    )
                run = []
            if e is not None:
                run.append(e)
    return dict(evidence=evidence, groups=groups)


def probe_marks(raw, routes, *, source, crops, wanted=None):
    return assess_marks(plan_marks(raw, routes, source=source, wanted=wanted), crops)


def read_mark_crops(media, plan, *, verified_media_sha256, native_size=None, threads=1):
    """Inspect only requested decoded frames. Never substitute an adjacent frame."""
    from .trajectory_replay_pixels import active as replay_pixels

    requests = plan["requests"]
    if not requests:
        return {}
    if not verified_media_sha256 or verified_media_sha256 != plan.get("media_sha256"):
        raise ValueError("A verified broadcast matching the plan is required")
    if threads not in (1, 2):
        raise ValueError("Expected one or two video decoder threads")
    x, y, w, h = plan["rect"]
    radius = max(20, ceil(plan["diameter"] * 12 / 18))
    if (pixels := replay_pixels(media)) is not None:
        return pixels.marks(plan, native_size, radius)
    import av

    out = {}
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        stream.thread_count = threads
        stream.thread_type = "FRAME"
        tick_ms = float(stream.time_base) * 1000.0
        container.seek(
            max(0, int(requests[0]["video_ms"] / tick_ms)), stream=stream, backward=True
        )
        i = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = frame.pts * tick_ms
            while i < len(requests) and t > requests[i]["video_ms"] + 0.001:
                i += 1
            if i == len(requests):
                break
            request = requests[i]
            if abs(t - request["video_ms"]) > 0.001:
                continue
            if (
                native_size
                and list(native_size) != [frame.width, frame.height]
                or not 0 <= x < x + w <= frame.width
                or not 0 <= y < y + h <= frame.height
            ):
                raise ValueError(
                    "The recorded minimap registration does not fit the decoded frame"
                )
            image = frame.to_ndarray(format="bgr24")
            for box in request["boxes"]:
                a, b = map(round, box["center_px"])
                cx, cy = x + a, y + b
                if not (
                    radius <= cx < frame.width - radius
                    and radius <= cy < frame.height - radius
                ):
                    continue
                out[box["detection_id"]] = image[
                    cy - radius : cy + radius + 1, cx - radius : cx + radius + 1
                ].copy()
            i += 1
            if i == len(requests):
                break
    return out
