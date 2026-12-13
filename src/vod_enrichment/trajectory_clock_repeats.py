"""Verify a single continuous HUD banner split into multiple named detections.

This is time evidence only. A certificate never removes a death from the
recorded feed, changes a life interval or joins tracks across a camera cut.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
import unicodedata

from .alignment import nonlive_frame
from .trajectory_clock import _finite
from .trajectory_countdown import MAX_BANNER_AGE_MS
from .trajectory_route_killfeed import _banner_parts, _banner_signature, _same_banner

STRIP = (1470, 90, 450, 240)
MAX_HOP_MS = 250


@dataclass(frozen=True)
class BannerTrace:
    player_uid: str
    appearances: tuple[float, ...]
    support: tuple[tuple[float, int], ...]
    cuts: tuple[float, ...]


def _graphic(strip, row, boundary):
    import cv2
    import numpy as np

    middle = round(23 + 39.1 * row)
    tile = (
        strip[middle - 10 : middle + 11, boundary - 130 : boundary - 5]
        .min(axis=2)
        .astype(np.float32)
    )
    ink = np.maximum(0, tile - np.percentile(tile, 35) - 8)
    graphic = cv2.GaussianBlur(ink, (3, 3), 0.6).ravel()
    graphic -= graphic.mean()
    return graphic / max(1e-6, float(np.linalg.norm(graphic)))


def banner_rows(image):
    """Read the same standard six rows as the named feed detector."""
    import cv2

    h, w = image.shape[:2]
    if abs(w / h - 16 / 9) > 0.025:
        return {}
    x, y, width, height = STRIP
    strip = image[
        round(y * h / 1080) : round((y + height) * h / 1080),
        round(x * w / 1920) : round((x + width) * w / 1920),
    ]
    if not strip.size:
        return {}
    if strip.shape[:2] != (height, width):
        strip = cv2.resize(strip, (width, height))
    rows = {}
    for row, crop, polarity, badge, portrait in _banner_parts(image, STRIP):
        label = _banner_signature(crop, portrait, polarity)
        if label is not None:
            boundary = 365 - crop.shape[1] - 2
            rows[row] = (label, _graphic(strip, row, boundary), bool(badge))
    return rows


def _same(left, right):
    return (
        not left[2]
        and not right[2]
        and _same_banner(left[0], right[0])
        and _same_banner(right[0], left[0])
        and float(left[1] @ right[1]) >= 0.86
    )


def _label(reading):
    text = unicodedata.normalize("NFKC", reading["text"]).casefold()
    return "".join(c for c in text if c.isalnum())


def _readings(feed, uid, episodes):
    if not episodes or any(
        event.get("source") != "named_opponent_killfeed"
        or event.get("victim_status_badge")
        or event.get("badge_reading")
        or len(event.get("readings", ())) != 2
        for event in episodes
    ):
        return None
    if any(
        e.get("player_uid") == uid
        for e in (*feed["replay_banners"], *feed["special_banners"])
    ):
        return None
    reads = []
    previous = None
    for event in episodes:
        a, b = event["readings"]
        start, end = _finite(event["video_ms"]), _finite(event["last_seen_ms"])
        if previous is not None and start <= previous:
            return None
        if (
            not start <= _finite(a["video_ms"]) <= _finite(b["video_ms"]) - 120
            or b["video_ms"] > end
        ):
            return None
        previous = end
        reads.extend((a, b))
    start = episodes[0]["video_ms"]
    if previous - start > MAX_BANNER_AGE_MS or any(
        e["video_ms"] <= previous and e.get("last_seen_ms", e["video_ms"]) >= start
        for e in feed["replay_banners"]
    ):
        return None
    if any(
        r["player_uid"] != uid
        or r["victim_status_badge"]
        or not 0.80 <= r["ocr_score"] <= 1
        or type(r["row"]) is not int
        or not 0 <= r["row"] < 6
        or r["color"] not in ("red", "teal")
        or not _label(r)
        for r in reads
    ):
        return None
    return reads if len({(r["color"], _label(r)) for r in reads}) == 1 else None


def _native_window(frames, start, end, round_uid):
    window = [f for f in frames if start - 0.01 <= f["video_ms"] <= end + 0.01]
    if (
        not window
        or abs(window[0]["video_ms"] - start) > 0.01
        or abs(window[-1]["video_ms"] - end) > 0.01
    ):
        return None
    if any(nonlive_frame(f) or f["round_uid"] != round_uid for f in window) or any(
        not 0 < b["video_ms"] - a["video_ms"] <= 100 for a, b in pairwise(window)
    ):
        return None
    return window


def compatible(left, right):
    """Compare successive glyphs without allowing the identity or side to change."""
    a, x, badge = left
    b, y, other_badge = right
    return (
        not badge
        and not other_badge
        and a[0] == b[0]
        and float(a[2] @ b[2]) >= 0.86
        and float(a[3] @ b[3]) >= 0.80
        and float(x @ y) >= 0.86
    )


def witnessed(support, images):
    """Require each hop to agree, including readable rows between named hits."""
    from bisect import bisect_left, bisect_right

    times = sorted(images)
    for (a, i), (b, j) in pairwise(support):
        if not 0 < round(b - a, 3) <= MAX_HOP_MS or not 0 <= i - j <= 1:
            return False
        left = images.get(a, {}).get(i)
        right = images.get(b, {}).get(j)
        if not left or not right or not compatible(left, right):
            return False
        reachable = {i}
        for t in times[bisect_right(times, a) : bisect_left(times, b)]:
            rows = images[t]
            hits = {
                r
                for r in (i, j)
                if r in rows
                and (compatible(rows[r], left) or compatible(rows[r], right))
            }
            if len(hits) > 1:
                return False
            # Only a missing crop may be skipped. Scrolling is upward.
            allowed = hits or {i, j} - rows.keys()
            reachable = {
                r for r in allowed if any(0 <= prior - r <= 1 for prior in reachable)
            }
            if not reachable:
                return False
    return len(support) >= 2


def _trace(uid, episodes, reads, frames, images, round_uid):
    start = episodes[0]["video_ms"]
    end = reads[-1]["video_ms"]
    window = _native_window(frames, start, end, round_uid)
    if window is None:
        return None
    players = [
        p for f in window for p in f.get("players", ()) if p["player_uid"] == uid
    ]
    if (
        any(p.get("verified_life_return") for p in players)
        or len(
            {
                p["life_segment_id"]
                for p in players
                if p.get("life_segment_id") is not None
            }
        )
        > 1
    ):
        return None
    native = {round(f["video_ms"], 3) for f in window}
    cuts = tuple(
        f["video_ms"]
        for f in window
        if f.get("cut") or f.get("validity", {}).get("cut")
    )
    crops = {}
    for t, rows in images.items():
        if start - 0.01 <= _finite(t) <= end + 0.01:
            key = round(t, 3)
            if key not in native or key in crops:
                return None
            crops[key] = rows
    refs = [crops.get(round(r["video_ms"], 3), {}).get(r["row"]) for r in reads]
    if any(
        g is None or g[2] or g[0][0] != (1 if read["color"] == "red" else -1)
        for read, g in zip(reads, refs, strict=True)
    ):
        return None
    # Two adjacent OCR episodes must also share a direct visual match. A chain
    # that slowly drifts from one portrait to another is insufficient.
    for i in range(0, len(refs) - 2, 2):
        if not any(_same(a, b) for a in refs[i : i + 2] for b in refs[i + 2 : i + 4]):
            return None
    points = []
    for t, rows in sorted(crops.items()):
        candidates = [
            (row, g) for row, g in rows.items() if any(_same(g, ref) for ref in refs)
        ]
        if len(candidates) > 1:
            return None
        if candidates:
            points.append((t, *candidates[0]))
    if not points or points[0][0] != round(start, 3) or points[-1][0] != round(end, 3):
        return None
    support = tuple((t, row) for t, row, _ in points)
    if any((round(r["video_ms"], 3), r["row"]) not in support for r in reads):
        return None
    if not witnessed(support, crops):
        return None
    for cut in cuts:
        # Nearby matches can span a blank graphic. They cannot overrule an
        # actual contrary portrait, faction or badge at the cut itself.
        pts = round(cut, 3)
        if pts not in crops or min(abs(t - cut) for t, _ in support) > 50:
            return None
        if any(t == pts for t, _ in support):
            continue
        before = next((row for t, row in reversed(support) if t < pts), None)
        after = next((row for t, row in support if t > pts), None)
        if (
            before is None
            or after is None
            or any(row in crops[pts] for row in (before, after))
        ):
            return None
    return BannerTrace(uid, tuple(e["video_ms"] for e in episodes), support, cuts)


def repeat_windows(feed):
    """Select image requests from video OCR alone, before seeing a replay."""
    if (
        feed.get("status") != "scanned"
        or tuple(feed["killfeed_layout"]["rect"]) != STRIP
    ):
        return
    grouped = defaultdict(list)
    for event in feed["events"]:
        grouped[event["player_uid"]].append(event)
    for uid, episodes in grouped.items():
        if len(episodes) < 2:
            continue
        reads = _readings(feed, uid, episodes)
        if reads:
            yield uid, episodes, reads


def trace_repeats(feed, frames, images):
    """Return only witnessed duplicates, keeping the original feed untouched."""
    result = []
    for uid, episodes, reads in repeat_windows(feed):
        trace = _trace(uid, episodes, reads, frames, images, feed["round_uid"])
        if trace is not None:
            result.append(trace)
    return tuple(result)
