"""Time-only witnesses for a banner first displayed below the six-row OCR crop."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from .trajectory_clock_repeats import (
    STRIP,
    _graphic,
    _native_window,
    _readings,
    _same,
    witnessed,
)
from .trajectory_countdown import MAX_BANNER_AGE_MS
from .trajectory_route_killfeed import (
    _ability_badge,
    _banner_parts,
    _banner_signature,
    _same_banner,
)


@dataclass(frozen=True)
class OverflowTrace:
    player_uid: str
    appearance: float
    last_seen_ms: float
    anchors: tuple[tuple[float, int], ...]
    preceding: tuple[float, ...]
    support: tuple[tuple[float, int], ...]

    @property
    def onset(self):
        return self.support[0][0]


def overflow_windows(feed):
    """Require a named sixth row before requesting any additional frames."""
    if (
        feed.get("status") != "scanned"
        or tuple(feed["killfeed_layout"]["rect"]) != STRIP
    ):
        return
    counts = Counter(e["player_uid"] for e in feed["events"])
    sixth = [
        r["video_ms"]
        for e in feed["events"]
        for r in e.get("readings", ())
        if r["row"] == 5 and not r["victim_status_badge"]
    ]
    for e in feed["events"]:
        uid = e["player_uid"]
        if counts[uid] != 1 or not (reads := _readings(feed, uid, [e])):
            continue
        earliest = e["last_seen_ms"] - MAX_BANNER_AGE_MS
        if (
            not any(earliest - 250 <= t < e["video_ms"] for t in sixth)
            or e["video_ms"] != reads[0]["video_ms"]
            or reads[0]["row"] == 0
            or any(
                r["video_ms"] <= e["last_seen_ms"]
                and r.get("last_seen_ms", r["video_ms"]) >= earliest
                for r in feed["replay_banners"]
            )
        ):
            continue
        yield e, earliest - 250, reads[-1]["video_ms"]


def stack_frame(image):
    """A fixed-size native crop. Do not infer an overflow row in a resized HUD."""
    if image.shape[:2] != (1080, 1920):
        return None
    edges = {i: 365 - crop.shape[1] - 2 for i, crop, _, _, _ in _banner_parts(image)}
    return image[90:380, 1470:1920].copy(), edges


def _sample(strip, row, x, sign):
    import numpy as np

    y = round(23 + 39.1 * row)
    band = strip[y - 10 : y + 11].astype(np.int16)
    signed = (band[:, :, 2] - band[:, :, 1]) * sign
    if (
        np.median(signed[:, x - 80 : x - 5]) >= -23
        or np.median(signed[:, x + 7 : 360]) <= 25
    ):
        return None
    label = _banner_signature(
        strip[y - 11 : y + 12, x + 2 : 365], strip[y - 13 : y + 14, 377:423], sign
    )
    if label is None:
        return None
    return label, _graphic(strip, row, x), _ability_badge(strip, y, x)


def _matches(graphic, refs):
    # Always use the measured OCR width as the reference. A background change
    # can move the detected left edge without changing the lettering.
    return (
        graphic
        and not graphic[2]
        and all(
            _same_banner(ref[0], graphic[0]) and float(graphic[1] @ ref[1]) >= 0.86
            for ref in refs
        )
    )


def coherent(trace):
    """Check the full row-by-row path, including the append and both OCR PTS."""
    points = trace.support
    before = trace.preceding
    anchors = trace.anchors
    if not points or len(before) < 3 or len(anchors) != 2:
        return False
    a, b = anchors
    return (
        trace.appearance == a[0]
        and trace.onset < a[0] <= b[0] - 120
        and b[0] <= trace.last_seen_ms <= trace.onset + MAX_BANNER_AGE_MS
        and points[0][1] == 6
        and sum(row == 6 for _, row in points) >= 3
        and a in points
        and points[-1] == b
        and 0 <= b[1] <= a[1] < 6
        and all(0 < t - s <= 50.001 for s, t in pairwise((*before, trace.onset)))
        and all(
            0 <= i - j <= 1 and 0 < t - s <= 75.001
            for (s, i), (t, j) in pairwise(points)
        )
    )


def trace_overflow(feed, event, frames, samples):
    """Backtrace from two agreeing readings, never from a replay timestamp."""
    if not samples or any(v is None for v in samples.values()):
        return None
    uid = event["player_uid"]
    reads = event["readings"]
    anchors = tuple((r["video_ms"], r["row"]) for r in reads)
    sign = 1 if reads[0]["color"] == "red" else -1
    edges = [samples.get(round(t, 3), (None, {}))[1].get(i) for t, i in anchors]
    if edges[0] is None or edges[0] != edges[1]:
        return None
    x = edges[0]
    refs = [_sample(samples[round(t, 3)][0], i, x, sign) for t, i in anchors]
    if not all(refs) or not _same(*refs):
        return None
    window = _native_window(frames, min(samples), max(samples), feed["round_uid"])
    if not window or [round(f["video_ms"], 3) for f in window] != sorted(samples):
        return None
    if any(
        f.get("cut")
        or f.get("validity", {}).get("cut")
        or any(
            p["player_uid"] == uid and p.get("verified_life_return")
            for p in f.get("players", ())
        )
        for f in window
    ):
        return None
    support, before, glyphs = [], [], {}
    for frame in window:
        t = frame["video_ms"]
        strip, rows = samples[round(t, 3)]
        crops = [_sample(strip, i, x, sign) for i in range(7)]
        glyphs[t] = {i: g for i, g in enumerate(crops) if g is not None}
        hits = [i for i, g in glyphs[t].items() if _matches(g, refs)]
        if len(hits) > 1:
            return None
        if hits:
            if not support and len(rows) != 6:
                return None
            support.append((t, hits[0]))
        elif not support:
            if len(rows) != 6 or crops[6] is not None:
                before.clear()
            else:
                before.append(t)
        else:
            # A brief weak read is harmless only while the same unbadged
            # two-color banner is still in place.
            g = crops[support[-1][1]]
            if not g or g[2]:
                return None
    trace = OverflowTrace(
        uid,
        event["video_ms"],
        event["last_seen_ms"],
        anchors,
        tuple(before[-3:]),
        tuple(support),
    )
    return trace if coherent(trace) and witnessed(support, glyphs) else None
