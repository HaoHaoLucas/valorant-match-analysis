"""Track native HUD rows through the transition from an inset to full frame."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, pairwise

from .trajectory_clock_repeats import (
    STRIP,
    _label,
    _readings,
    _same,
    _native_window,
    witnessed,
)
from .trajectory_countdown import MAX_BANNER_AGE_MS
from .trajectory_route_killfeed import _same_banner


@dataclass(frozen=True)
class InsetTrace:
    player_uid: str
    round_uid: str
    media_sha256: str
    width: int
    # Each source is a distinct named episode with two actual OCR readings.
    references: tuple[tuple[str, tuple[tuple[float, int], ...]], ...]
    support: tuple[tuple[float, int], ...]
    dual: int

    @property
    def earlier(self):
        return tuple(k for k, _ in self.references) == (self.round_uid,)


@dataclass(frozen=True)
class _Reference:
    uid: str
    key: str
    label: str
    reads: tuple
    anchors: tuple
    last: float


def _references(original, records, gallery, images, widths):
    for key, (obs, feed) in records.items():
        if (
            obs.media_sha256 != original.media_sha256
            or key.rpartition("-r")[0] != original.round_uid.rpartition("-r")[0]
            or key != feed["round_uid"]
            or key != obs.round_uid
            or tuple((e["player_uid"], e["video_ms"]) for e in feed["events"])
            != obs.appearances
        ):
            raise ValueError("Mismatched inset reference")
        lo, hi = obs.video_window
        local = key == original.round_uid
        if (
            feed.get("status") != "scanned"
            or tuple(feed["killfeed_layout"]["rect"]) != STRIP
            or not local
            and not (hi < original.video_window[0] or lo > original.video_window[1])
        ):
            continue
        counts = Counter(uid for uid, _ in obs.appearances)
        for event in feed["events"]:
            uid = event["player_uid"]
            readings = _readings(feed, uid, [event])
            if (
                counts[uid] != 1
                or not readings
                or len(_label(readings[0])) < 3
                or not lo <= event["video_ms"] <= event["last_seen_ms"] <= hi
                or any(r["video_ms"] in obs.blocked_pts for r in readings)
                and not local
            ):
                continue
            pts = tuple((round(r["video_ms"], 3), r["row"]) for r in readings)
            sign = 1 if readings[0]["color"] == "red" else -1
            crops = images if local else gallery
            anchors = tuple(crops.get(t, {}).get(row) for t, row in pts)
            if any(not g or g[0][0] != sign for g in anchors) or not _same(*anchors):
                continue
            # A zoomed reading requires a second native full-size confirmation.
            if local and not any(
                widths[t] == 1920
                and (raw := gallery.get(t, {}).get(row))
                and _same(raw, anchor)
                for (t, row), anchor in zip(pts, anchors, strict=True)
            ):
                continue
            yield _Reference(
                uid, key, _label(readings[0]), pts, anchors, event["last_seen_ms"]
            )


def _append_edge(times, images, support):
    """A readable new row must have been appended to a contiguous stack."""
    start, row = support[0]
    if row < 1:
        return None
    pos = times.index(start)
    while pos > 0 and row in images[times[pos - 1]]:
        pos -= 1
    edge = times[pos]
    if start - edge > 250 or set(images[edge]) != set(range(row + 1)):
        return None
    start_pos = bisect_right(times, edge - 500) - 1
    if start_pos < 0 or edge - times[start_pos] > 600:
        return None
    preceding = [images[t] for t in times[start_pos:pos]]
    if (
        len(preceding) < 4
        or any(
            not rows or len(rows) > row or set(rows) != set(range(len(rows)))
            for rows in preceding
        )
        or any(not 0 <= len(b) - len(a) <= 1 for a, b in pairwise(preceding))
        or any(len(rows) != row for rows in preceding[-2:])
    ):
        return None
    if edge < start and not witnessed(
        [(t, row) for t in times[pos:] if t <= start], images
    ):
        return None
    return times[start_pos]


def _certify(original, frames, width, widths, images, small, uid, hits, refs, *, local):
    if len(hits) < 3:
        return None
    support = tuple((t, row) for t, row, _ in hits)
    start, end = support[0][0], support[-1][0]
    if not 500 <= end - start <= MAX_BANNER_AGE_MS or not witnessed(support, images):
        return None
    times = list(images)
    before = _append_edge(times, images, support)
    if before is None:
        return None
    span = [t for t in times if before <= t <= end]
    native = _native_window(frames, before, end, original.round_uid)
    if (
        not native
        or [round(f["video_ms"], 3) for f in native] != span
        or any(f.get("cut") or f.get("validity", {}).get("cut") for f in native)
        or any(not widths[t] or t <= start + 500 and t not in small for t in span)
        or any(
            p["player_uid"] == uid and p.get("verified_life_return")
            for f in native
            for p in f.get("players", ())
        )
    ):
        return None
    if local:
        if (
            widths[end] != 1920
            or any(widths[a] > widths[b] for a, b in pairwise(span))
            or end != refs[0].reads[-1][0]
            or not set(refs[0].reads) <= set(support)
            or sum(t <= start + 250 and n >= 2 for t, i, n in hits) < 2
        ):
            return None
    else:
        first = [n for t, i, n in hits if t <= start + 500]
        if (
            not set(span) <= small
            or len(first) < 3
            or min(first) < 2
            or hits[-1][2] < 2
            or len({r.key for r in refs}) < 2
        ):
            return None
    return InsetTrace(
        uid,
        original.round_uid,
        original.media_sha256,
        width,
        tuple(sorted((r.key, r.reads) for r in refs)),
        support,
        sum(n >= 2 for _, _, n in hits),
    )


def _identity(graphic, anchor):
    return (
        not graphic[2]
        and _same_banner(graphic[0], anchor[0])
        and _same_banner(anchor[0], graphic[0])
    )


def trace_inset(original, frames, records, gallery, width, table):
    """Use a full episode match locally and only victim identity across rounds."""
    if records[original.round_uid][0] != original or not 1280 <= width <= 1840:
        raise ValueError("Unexpected inset scope")
    images = {t: table[t][2] for t in sorted(table)}
    widths = {t: w for t, (w, _, _) in table.items()}
    small = {t for t, (w, valid, _) in table.items() if w == width and valid}
    refs = list(_references(original, records, gallery, images, widths))
    feed = records[original.round_uid][1]
    protected = {
        e["player_uid"]
        for field in ("events", "special_banners", "replay_banners")
        for e in feed[field]
    }
    if any(
        e["video_ms"] <= max(images)
        and e.get("last_seen_ms", e["video_ms"]) >= min(images)
        for e in feed["replay_banners"]
    ):
        return ()
    result = []
    others = []
    for ref in refs:
        if ref.key != original.round_uid:
            others.append(ref)
            continue
        hits = []
        for t, rows in images.items():
            if not ref.last - MAX_BANNER_AGE_MS - 0.001 <= t <= ref.reads[-1][0]:
                continue
            for i, g in rows.items():
                votes = sum(_same(g, a) for a in ref.anchors)
                if votes:
                    hits.append((t, i, votes))
        proof = _certify(
            original,
            frames,
            width,
            widths,
            images,
            small,
            ref.uid,
            hits,
            [ref],
            local=True,
        )
        if proof:
            result.append(proof)

    # Do not accept a single prior round twice, even if its banner persisted.
    matches, used, ambiguous = defaultdict(list), defaultdict(set), set()
    for t, rows in images.items():
        if t not in small:
            continue
        for i, g in rows.items():
            found = [r for r in others if all(_identity(g, a) for a in r.anchors)]
            if len({(r.uid, r.label) for r in found}) > 1:
                ambiguous.update(r.uid for r in found)
            elif found and found[0].uid not in protected:
                uid = found[0].uid
                matches[uid].append((t, i, len({r.key for r in found})))
                used[uid].update(r.key for r in found)
    for uid, hits in matches.items():
        if uid in ambiguous:
            continue
        sources = [r for r in others if r.uid == uid and r.key in used[uid]]
        if len({r.label for r in sources}) != 1:
            continue
        proof = _certify(
            original,
            frames,
            width,
            widths,
            images,
            small,
            uid,
            hits,
            sources,
            local=False,
        )
        if proof:
            result.append(proof)
    if (
        sum(not p.earlier for p in result) > 1
        or len({p.player_uid for p in result}) != len(result)
        or any(
            set(a.support).intersection(b.support) for a, b in combinations(result, 2)
        )
    ):
        return ()
    return tuple(result)


def valid_inset(trace, obs):
    """Verify source scope, row progression and timing before applying a trace."""
    uid = trace.player_uid
    pts = trace.support
    if (
        trace.round_uid != obs.round_uid
        or trace.media_sha256 != obs.media_sha256
        or uid.rpartition("-")[0] != obs.round_uid.rpartition("-r")[0]
        or not 1280 <= trace.width <= 1840
        or len(pts) < 3
        or not 1 <= pts[0][1] < 6
        or not 500 <= pts[-1][0] - pts[0][0] <= MAX_BANNER_AGE_MS
        or not obs.video_window[0] <= pts[0][0] < pts[-1][0] <= obs.video_window[1]
        or not any(a <= pts[0][0] <= b for a, b in obs.outages)
        or any(
            not 0 < round(b - a, 3) <= 250 or not 0 <= i - j <= 1 or not 0 <= j < 6
            for (a, i), (b, j) in pairwise(pts)
        )
        or not 2 <= trace.dual <= len(pts)
    ):
        return False
    sources = set()
    for key, readings in trace.references:
        if (
            key in sources
            or key.rpartition("-r")[0] != obs.round_uid.rpartition("-r")[0]
            or len(readings) != 2
            or not 120 <= round(readings[1][0] - readings[0][0], 3) <= MAX_BANNER_AGE_MS
            or any(not 0 <= row < 6 for _, row in readings)
        ):
            return False
        sources.add(key)
    seen = [t for u, t in obs.appearances if u == uid]
    if trace.earlier:
        named = trace.references[0][1]
        return (
            len(seen) == 1
            and pts[0][0] < seen[0] <= named[0][0] + 0.001
            and named[0] in pts
            and named[1] == pts[-1]
        )
    return (
        not seen
        and obs.round_uid not in sources
        and len(sources) >= 2
        and trace.dual >= 3
        and all(
            not obs.video_window[0] <= t <= obs.video_window[1]
            for _, r in trace.references
            for t, _ in r
        )
    )
