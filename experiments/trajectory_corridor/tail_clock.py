"""Score a separate tail after the last accepted feed anchor.

Only replay events, HUD timer readings, feed identities and frame continuity
determine coverage. Existing clocks, life states and positions are left intact.
"""

from dataclasses import asdict, dataclass
from itertools import pairwise
from statistics import median

from experiments.trajectory_attribution.validation import (
    reference_samples,
    score_samples,
)
from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_clock import (
    MAX_FRAME_ERROR_MS,
    ClockPolicy,
    FrameIndex,
    RoundClock,
    _finite,
    fit_clock,
)
from src.vod_enrichment.trajectory_precision_clock import (
    SnapshotClock,
    snapshot_boundaries,
)

_MAX_TIMER_OFFSET_ERROR_MS = 300


@dataclass(frozen=True)
class Anchor:
    reason: str
    rib_ms: float
    video_ms: float
    player_uid: str | None = None

    @property
    def offset(self):
        return self.video_ms - self.rib_ms


@dataclass(frozen=True)
class Span:
    first: Anchor
    last: Anchor
    first_pts: float
    last_pts: float


@dataclass(frozen=True)
class Tail:
    reason: str
    live_end_ms: float | None = None
    spans: tuple[Span, ...] = ()
    timer_offset_ms: float | None = None
    countdown_edges: int = 0

    def supported(self, t, pts, last):
        return t > last and any(
            span.first.rib_ms <= t <= span.last.rib_ms
            and span.first_pts <= pts <= span.last_pts
            for span in self.spans
        )


@dataclass(frozen=True)
class _TailClock:
    """Retain the original projection while replacing only the eligibility test."""

    projection: SnapshotClock
    intervals: Tail

    def contains(self, rib_ms):
        return self.intervals.supported(
            rib_ms, self.video_ms(rib_ms), self.projection.base.last
        )

    def video_ms(self, rib_ms):
        return self.projection.video_ms(rib_ms)


def _terminal(rnd):
    """Separate action from the post-round timer. RIB duration includes both."""
    events = rnd["events"]
    win = rnd.get("winType")
    outcomes = [e for e in events if e["type"] in ("defuse", "explode")]
    if outcomes and win not in ("bombExploded", "bombDefused"):
        return None
    if win == "timeExpired":
        end = rnd["freezetimeEndT"] + 100_000
    elif win == "opponentEliminated":
        end = max(
            (_finite(e["t"]) for e in events if e["type"] == "kill"), default=None
        )
    elif win in ("bombExploded", "bombDefused"):
        wanted = "explode" if win == "bombExploded" else "defuse"
        end = (
            _finite(outcomes[0]["t"])
            if len(outcomes) == 1 and outcomes[0]["type"] == wanted
            else None
        )
    else:
        return None
    if end is None or not 5500 <= _finite(rnd["durationMs"]) - end <= 7500:
        return None
    return end


def _segments(index, readings):
    """A dropped display cannot connect two segments across a cut or replay."""
    by_pts = {t: i for i, t in enumerate(index.times)}
    previous = None
    last_visible = float("-inf")
    segment = []
    for t, kind, value in readings:
        if _finite(t) not in by_pts or previous is not None and t <= previous:
            raise ValueError("Expected ordered timer readings on the native PTS grid")
        if kind == "white":
            if type(value) is not int or not 0 <= value < 600:
                raise ValueError("Invalid timer digit")
        elif kind not in ("red", "spike", "blank", "unknown") or value is not None:
            raise ValueError("Invalid timer observation")
        i = by_pts[t]
        frame = index.frames[i]
        flags = frame.get("validity", {})
        blocked = nonlive_frame(frame) or frame.get("cut") or flags.get("cut")
        if not valid_minimap_frame(frame):
            # A brief lost minimap can leave the clock intact. Neither an
            # unreadable display nor an extended outage can bridge a gap.
            blocked = (
                blocked
                or kind in ("blank", "unknown")
                or not segment
                or t - last_visible > 350
            )
        else:
            last_visible = t
        if segment and (blocked or i != by_pts[previous] + 1 or t - previous > 50):
            yield segment
            segment = []
        if not blocked:
            segment.append((t, kind, value))
        previous = t
    if segment:
        yield segment


def _moves(rows):
    """Sustained readings on each side of a native transition."""
    runs = []
    for t, kind, value in rows:
        if runs and runs[-1][:2] == [kind, value]:
            runs[-1][3] = t
            runs[-1][4] += 1
        else:
            runs.append([kind, value, t, t, 1])
    stable = [r for r in runs if r[4] >= 4 and r[3] - r[2] >= 90]
    for a, b in pairwise(stable):
        # The red tint fades in over several frames after the final white
        # 0:15. The first lost white frame brackets the actual timer change.
        if a[:2] == ["white", 15] and b[0] == "red" and b[2] - a[3] <= 175:
            following = next(t for t, _, _ in rows if t > a[3])
            yield a, b, (a[3] + following) / 2
        elif b[2] - a[3] <= 75:
            yield a, b, (b[2] + a[3]) / 2


def _anchors(rows, action, plant, end):
    for a, b, pts in _moves(rows):
        if a[0] == b[0] == "white" and a[1] == b[1] + 1:
            if 15 <= b[1] <= 98:
                yield Anchor("countdown", action + (99 - b[1]) * 1000, pts)
            elif 1 <= b[1] <= 5:
                yield Anchor("post_round", end + (6 - b[1]) * 1000, pts)
        if a[:2] == ["white", 15] and b[0] == "red":
            yield Anchor("red_start", action + 85_000, pts)
        if plant and a[0] in ("white", "red", "unknown") and b[0] == "blank":
            if any(pts + 500 <= p <= pts + 1600 and k == "spike" for p, k, _ in rows):
                yield Anchor("plant", plant, pts)


def _continuous(rows, left, right, origin, action, plant, end):
    """Reject pauses, timer jumps and unsupported static markers."""
    a, b = left.rib_ms, right.rib_ms
    if a >= b or abs(left.offset - right.offset) > MAX_FRAME_ERROR_MS:
        return False
    if b - a > 4000:
        spike = (
            plant is not None
            and plant <= a < end
            and b - a <= 50_000
            and right.reason in ("post_round", "banner")
        )
        red = (
            left.reason in ("red_start", "feed")
            and a >= action + 85_000
            and right.reason in ("post_round", "plant", "banner")
            and b - a <= 20_000
        )
        if not (spike or red):
            return False
    bad_since = None
    for t, kind, value in rows:
        if not left.video_ms <= t <= right.video_ms:
            continue
        x = t - origin
        if x >= end - 150:
            # The spike icon can linger through the first part of 0:06.
            if x < end + 1100:
                continue
            countdown_end = end + 6000
            expect = "white"
        elif plant and x >= plant - 150:
            if x <= plant + 1600:
                continue
            expect = "spike"
        elif x >= action + 85_000:
            expect = "red"
        else:
            countdown_end = action + 99_000
            expect = "white"
        if expect == "white":
            if kind == "white" and not -125 <= x + value * 1000 - countdown_end <= 1125:
                return False
            ok = kind == "white"
            limit = 1500
        else:
            ok = kind == expect
            limit = 200
        if ok:
            bad_since = None
        elif bad_since is None:
            bad_since = t
        elif t - bad_since > limit:
            return False
    return True


def _banner_anchors(evidence, rnd, feed, fit, origin, end):
    """Use a visually continuous split banner only for a unique RIB victim."""
    for trace in evidence.repeats:
        uid = trace.player_uid
        deaths = [
            e["t"]
            for e in rnd["events"]
            if e["type"] == "kill" and str(e["targetId"]) == uid.rsplit("-", 1)[-1]
        ]
        times = tuple(e["video_ms"] for e in feed["events"] if e["player_uid"] == uid)
        if (
            len(deaths) != 1
            or not fit.clock.last < deaths[0] <= end
            or len(times) < 2
            or times != trace.appearances
            or len(trace.support) < 2 * len(times)
            or trace.support[0][0] != round(times[0], 3)
            or trace.support[-1][0] < times[-1] + 119.999
        ):
            continue
        anchor = Anchor("banner", deaths[0], times[0] - fit.policy.latency_ms, uid)
        if abs(anchor.offset - origin) <= 100:
            yield anchor


def fit_tail(rnd, index, feed, sync, evidence):
    """Freeze separately supported intervals using no player coordinates."""
    if not sync or not feed or evidence is None or not index.times:
        return Tail("missing_evidence")
    uid = evidence.round_uid
    map_uid = uid.rpartition("-r")[0]

    def same_map(player):
        player_uid = player.get("player_uid")
        if not isinstance(player_uid, str):
            return False
        prefix, _, pid = player_uid.rpartition("-")
        return prefix == map_uid and bool(pid)

    if (
        not map_uid
        or len(evidence.media_sha256) != 64
        or feed["asset_id"] != evidence.media_sha256[:24]
        or feed["round_uid"] != uid
        or not uid.endswith(f"-r{rnd['roundNum']:03d}")
        or any(f["round_uid"] != uid for f in index.frames)
        or any(not same_map(item) for item in feed["events"])
        or any(not same_map(p) for f in index.frames for p in f.get("players", ()))
    ):
        raise ValueError("Mismatched round or media in tail evidence")
    fit = fit_clock(rnd["events"], feed["events"], ClockPolicy(latency_ms=300))
    if fit.sync() != sync:
        return Tail("feed_mismatch")
    if len({p for _, p in fit.inliers}) < 2 or any(
        a < b and x > y for a, x in fit.inliers for b, y in fit.inliers
    ):
        return Tail("disputed_feed")
    for _, p in fit.inliers:
        frame = index.nearest(p)
        if frame is None or abs(frame["video_ms"] - p) > 0.001:
            return Tail("ineligible_feed")
    action = _finite(rnd["freezetimeEndT"])
    end = _terminal(rnd)
    if not end or end < sync["last"] or action > sync["first"]:
        return Tail("unknown_terminal")
    plants = [
        _finite(e["t"]) for e in rnd["events"] if e["type"] == "plant" and e["t"] < end
    ]
    if (
        len(plants) > 1
        or any(p < action or p >= action + 100_000 for p in plants)
        or (rnd["winType"] in ("bombExploded", "bombDefused") and len(plants) != 1)
        or (rnd["winType"] == "timeExpired" and plants)
    ):
        return Tail("disputed_plant")
    plant = next(iter(plants), None)
    last_feed = [p for t, p in fit.inliers if t == sync["last"]]
    parts = []
    origins = []
    # Buying can show both the post-round digits and an apparent action
    # countdown. Keep every PTS consistent with the verified round and any
    # admissible HUD offset, including the full settlement period.
    earliest = action + sync["offset"] - _MAX_TIMER_OFFSET_ERROR_MS
    latest = rnd["durationMs"] + sync["offset"] + _MAX_TIMER_OFFSET_ERROR_MS
    for rows in _segments(index, evidence.readings):
        rows = [row for row in rows if earliest <= row[0] <= latest]
        if not rows:
            continue
        anchors = list(_anchors(rows, action, plant, end))
        parts.append((rows, anchors))
        origins.extend(a for a in anchors if a.reason == "countdown")
    if len({a.rib_ms for a in origins}) < 5:
        return Tail("insufficient_timer", end, countdown_edges=len(origins))
    offsets = [a.offset for a in origins]
    origin = median(offsets)
    if (
        abs(origin - sync["offset"]) > _MAX_TIMER_OFFSET_ERROR_MS
        or any(abs(x - origin) > 125 for x in offsets)
        or any(a.rib_ms >= b.rib_ms for a, b in pairwise(origins))
    ):
        return Tail("timer_conflict", end, (), origin, len(origins))
    banners = tuple(_banner_anchors(evidence, rnd, feed, fit, origin, end))
    spans = []
    for rows, anchors in parts:
        if rows[-1][0] <= sync["last"] + origin:
            continue
        if any(abs(anchor.offset - origin) > 150 for anchor in anchors):
            continue
        anchors.extend(
            a
            for a in banners
            if rows[0][0] <= a.video_ms
            and a.video_ms + fit.policy.latency_ms <= rows[-1][0]
            and index.nearest(a.video_ms + fit.policy.latency_ms)
        )
        anchors.sort(key=lambda a: a.video_ms)
        # A unique, corroborated feed detection may start an interval when the
        # timer already shows the spike. Preserve the established feed delay.
        # A split or duplicate victim never appears in fit.inliers.
        if (
            len(last_feed) == 1
            and rows[0][0] <= last_feed[0] - fit.policy.latency_ms
            and last_feed[0] <= rows[-1][0]
            and index.nearest(last_feed[0]) is not None
            and not any(a.rib_ms <= sync["last"] for a in anchors)
        ):
            marker = Anchor("feed", sync["last"], last_feed[0] - fit.policy.latency_ms)
            if abs(marker.offset - origin) <= 100:
                anchors.insert(0, marker)
        for left, right in pairwise(anchors):
            if right.rib_ms <= sync["last"]:
                continue
            if _continuous(rows, left, right, origin, action, plant, end):
                spans.append(Span(left, right, rows[0][0], rows[-1][0]))
    return Tail(
        "supported" if spans else "no_bracket", end, tuple(spans), origin, len(origins)
    )


def audit_tail(replay, rnd, frames, feed, sync, shift_ms, *, evidence=None):
    """Report new action and post-round samples without extending legacy gates."""
    index = FrameIndex(frames)
    tail = fit_tail(rnd, index, feed, sync, evidence)
    result = dict(
        timing=asdict(tail),
        sync=dict(sync) if sync else None,
        shift_ms=shift_ms,
        media_sha256=evidence.media_sha256 if evidence else None,
        round_uid=evidence.round_uid if evidence else None,
        action=[],
        post_round=[],
    )
    if not tail.spans:
        return result
    clock = _TailClock(
        SnapshotClock(
            RoundClock.from_sync(sync), _finite(shift_ms), snapshot_boundaries(index)
        ),
        tail,
    )
    for row in score_samples(reference_samples(replay, rnd), index, clock):
        scope = "action" if row["rib_ms"] <= tail.live_end_ms else "post_round"
        result[scope].append(row)
    return result
