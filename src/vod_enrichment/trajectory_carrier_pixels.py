"""Check exact native images, card identity and marker shape independently of motion."""

from bisect import bisect_left
from itertools import pairwise
from math import dist, isfinite
from pathlib import Path

import cv2
import numpy as np

from .hud_candidates import card_rect
from .media import frames
from .trajectory_carrier_sites import Rejected, _valid, need, references, native_pixel
from .trajectory_spike_carrier import minimap_spike, named_carrier
from .trajectory_team_paths import valid_point
from .trajectory_transient_marks import _features
from .trajectory_v2 import SPEED
from .trajectory_video_hud import RoundHUD
from .trajectory_visual_trials import transform


def mask(image):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    return (
        (r > 155)
        & (g > 145)
        & (b < 125)
        & (r - b > 45)
        & (g - b > 40)
        & (np.abs(r - g) < 100)
    ).astype("uint8")


def chroma(image):
    b, g, r = image.astype(np.float32).transpose(2, 0, 1)
    return np.maximum(0, r + g - 2 * b)


def fit(scene, job, frames):
    samples = references(job)
    pts = {v["t"] for v in samples}
    seen = set()
    size = 2 * round(0.45 * scene.raw["avatar_diameter_px"]) + 1
    x, y, w, h = scene.src["registration"]["rect"]
    chips = []
    for t, actual, frame in frames:
        if t not in pts or t in seen or not abs(t - actual) <= 0.001:
            raise Rejected("Unbound item reference")
        seen.add(t)
        b = scene.spk[t]
        roi = frame[y : y + h, x : x + w]
        need(roi.shape[:2] == (h, w), "invalid_calibration_crop")
        spot = minimap_spike(roi, scene.raw["avatar_diameter_px"])
        if (
            not spot
            or dist(spot, b["minimap_spike_crop_px"]) > 0.01
            or b["player_uid"] == job["uid"]
            or job["start"] <= t <= job["stop"]
        ):
            raise Rejected("Non-independent item reference")
        chips.append(cv2.getRectSubPix(roi, (size, size), tuple(spot)))
    if seen != pts or len(chips) < 8:
        raise Rejected("Insufficient calibration")
    atlas = (np.mean([mask(c) for c in chips], axis=0) * 255).astype("uint8")
    heat = chroma(np.median(np.stack(chips), axis=0))
    return atlas, heat


def locate(roi, model, old=None):
    atlas, heat = model
    size = len(atlas)
    yellow = mask(roi)
    score = cv2.matchTemplate(yellow * 255, atlas, cv2.TM_CCOEFF_NORMED)
    peak, (x, y) = cv2.minMaxLoc(score)[1::2]
    cv2.circle(score, (x, y), size + 1, -1, -1)
    runner = float(score.max())
    chip = roi[y : y + size, x : x + size]
    evidence = float(cv2.matchTemplate(chroma(chip), heat, cv2.TM_CCOEFF_NORMED)[0, 0])
    ys, xs = np.nonzero(yellow[y : y + size, x : x + size])
    if not len(xs):
        return None
    center = [float(x + xs.mean()), float(y + ys.mean())]
    legacy = None
    if old and dist(center, old) > size:
        q = cv2.getRectSubPix(roi, (size + 4, size + 4), tuple(old))
        legacy = [
            float(cv2.matchTemplate(src, tmp, cv2.TM_CCOEFF_NORMED).max())
            for src, tmp in ((mask(q) * 255, atlas), (chroma(q), heat))
        ]
    return dict(
        pixel=center,
        peak=peak,
        runner=runner,
        chroma=evidence,
        yellow=len(xs),
        old=old,
        legacy=legacy,
    )


def observe_scene(scene, model, frames):
    """Read the actual named HUD and image independently from the path solver."""
    h = RoundHUD(scene.src, {})
    cards = [card_rect(h.layout, i) for i in range(len(h.roster))]
    x, y, w, height = scene.src["registration"]["rect"]
    dia = scene.raw["avatar_diameter_px"]
    side = round(21 * dia / 18)
    samples = {}
    for t, actual, image in frames:
        if t not in scene.index or t in samples or not abs(actual - t) <= 0.001:
            raise Rejected("Unbound image")
        roi = image[y : y + height, x : x + w]
        need(roi.shape[:2] == (height, w), "invalid_minimap_crop")
        who = named_carrier(image, h.roster, h.templates, cards)
        item = locate(roi, model, minimap_spike(roi, dia))
        attrs = {}
        for d in scene.obs.get(t, {}).get("detections", ()):
            need(native_pixel(scene, d.get("center_px")), "unregistered_native_center")
            a, b = d["center_px"]
            if not (
                side // 2 <= a < w - side // 2 and side // 2 <= b < height - side // 2
            ):
                continue
            tile = cv2.getRectSubPix(
                roi, (side, side), (float(a) - 0.5, float(b) - 0.5)
            )
            if side != 21:
                tile = cv2.resize(tile, (21, 21), interpolation=cv2.INTER_CUBIC)
            attrs[d["detection_id"]] = _features(tile, 0)
        samples[t] = dict(t=t, actual=actual, name=who, item=item, features=attrs)
    return samples


def _legacy(s, f, t, row, diam, uid):
    """Only an isolated off-surface shape failure with raw-pixel counterevidence can be discounted."""
    item = row["item"]
    old = item["old"]
    px = item["pixel"]
    registered = s.src["registration"]
    if t in s.spk:
        old_sample = s.spk[t]
        need(
            _valid(s, t, uid, old_sample)
            and old
            and 0 < old_sample.get("radius_percent", 0) <= 8
            and list(row["name"][2]) == old_sample.get("hud_badge_rect_px")
            and abs(row["name"][1] - old_sample["hud_badge_score"]) < 0.01
            and dist(old_sample["minimap_spike_crop_px"], old) < 0.01,
            "source_badge_conflict",
        )
    if not old or dist(old, px) <= 0.20 * diam:
        return None
    loc = transform(old, registered)
    d = 100 * diam / registered["rect"][2]
    shape = item["legacy"]
    need(
        shape
        and shape[0] < 0.35
        and shape[1] < 0.65
        and valid_point(loc)
        and f.distance_at(loc) > 1.5
        and dist(old, px) > 2 * diam,
        "unresolved_legacy_item",
    )
    i = bisect_left(s.ot, t)
    near = [t] if t in s.obs else s.ot[max(0, i - 1) : i + 1]
    need(
        near
        and all(
            abs(a - t) <= 75
            and all(
                dist(loc, p["position"]) > 1.5 * d
                for p in s.tm[a]["players"]
                if p.get("observation_ids") and valid_point(p.get("position"))
            )
            and all(
                dist(loc, q["center_plot"]) > 1.5 * d
                for q in s.obs[a]["detections"]
                if valid_point(q.get("center_plot"))
            )
            for a in near
        ),
        "plausible_detached_item",
    )
    return dict(t=t, old=old, score=shape, new=px, original=t in s.spk)


def _frames(s, f, job, read, ts):
    u = job["uid"]
    diam = s.raw["avatar_diameter_px"]
    offset = job["profile"]["offset"]
    estimates = {}
    rejected = []
    cards = set()
    need(s.continuous(ts, u) and all(t in read for t in ts), "discontinuous")
    need(all(2 < b - a <= 42 for a, b in pairwise(ts)), "sparse_presentation_grid")
    need(all(t in s.index for t in s.spk if ts[0] <= t <= ts[-1]), "off_grid_claim")
    for t in ts:
        row = read.get(t)
        need(
            row and row.get("t") == t and abs(row["actual"] - t) <= 0.001,
            "frame_identity",
        )
        h = row["name"]
        m = row["item"]
        need(h and h[0] == u and 0.63 <= h[1] <= 1, "named_badge")
        cards.add(tuple(h[2]))
        need(
            m
            and 0.55 <= m["peak"] <= 1.00001
            and -1 <= m["runner"] <= m["peak"] - 0.15
            and 0.75 <= m["chroma"] <= 1.00001
            and 0.08 * diam * diam <= m["yellow"] <= diam * diam
            and len(m["pixel"]) == 2
            and all(isfinite(a) for a in m["pixel"]),
            "marker_shape",
        )
        other = _legacy(s, f, t, row, diam, u)
        if other:
            rejected.append(other)
        estimates[t] = [a + b * diam for a, b in zip(m["pixel"], offset, strict=True)]
    need(len(cards) == 1, "name_card_switched")
    need(
        all(dist(estimates[a], estimates[b]) <= 0.20 * diam for a, b in pairwise(ts)),
        "moving_item_discontinuity",
    )
    # Do not extend a single-pixel counterexample to a run of detached badges.
    observed = [r for r in rejected if r["original"]]
    need(len(observed) <= 1, "repeated_detached_source")
    for row in rejected:
        i = s.index[row["t"]]
        need(
            ts[0] < row["t"] < ts[-1]
            and all(
                dist(row["old"], estimates[k]) > 2 * diam
                for k in (s.times[i - 1], s.times[i + 1])
            ),
            "edge_or_reachable_item",
        )
    need(
        all(
            b["t"] - a["t"] > 500
            or dist(a["old"], b["old"])
            > 2 * diam
            + (b["t"] - a["t"]) * SPEED * s.src["registration"]["rect"][2] / 100
            for a, b in pairwise(rejected)
        ),
        "coherent_detached_run",
    )
    return estimates, rejected


def exact_images(src, times, *, dense):
    """Yield one image per request. An unexpected decoded frame invalidates a dense run."""
    need(
        times
        and all(2 < b - a and (not dense or b - a <= 42) for a, b in pairwise(times)),
        "sparse_presentation_grid",
    )
    start = 0
    for i, last in enumerate(times):
        if i + 1 < len(times) and times[i + 1] - last < 2500:
            continue
        requested = times[start : i + 1]
        n = 0
        for actual, image in frames(
            Path(src["media_path"]),
            requested[0] - 1,
            last + 1.001,
            fps=None,
            decode_threads=1,
        ):
            if not dense and n < len(requested) and actual < requested[n] - 1:
                continue
            need(
                n < len(requested) and abs(actual - requested[n]) <= 0.001,
                "decoder_mismatch",
            )
            yield requested[n], actual, image
            n += 1
        need(n == len(requested), "decoder_short_read")
        start = i + 1


def capture(s, job, decode=exact_images):
    samples = references(job)
    model = fit(s, job, decode(s.src, [r["t"] for r in samples], dense=False))
    ts = s.times[s.index[job["start"]] : s.index[job["stop"]] + 1]
    return observe_scene(s, model, decode(s.src, ts, dense=True))
