"""Independent visual checks for event time. Never expand a snapshot clock."""

from dataclasses import asdict
from itertools import pairwise
from statistics import median

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite, fit_clock
from src.vod_enrichment.trajectory_event_drift import EventWindow
from src.vod_enrichment.trajectory_portrait_calibration import _continuous
from src.vod_enrichment.trajectory_portrait_witnesses import _loss


def plant_edges(pts, yellow, timer):
    """Bracket a plant using local yellow and countdown digit pixel counts.

    Supply one continuous live 720p clip at native PTS. Count bright digits
    in the central timer and yellow pixels around the stationary spike marker.
    The estimated event time is never used to select between multiple edges.
    """
    if len(pts) != len(yellow) or len(timer) != len(pts):
        raise ValueError("Mismatched plant samples")
    if any(type(v) is not int or v < 0 for v in (*yellow, *timer)):
        raise ValueError("Invalid pixel counts")
    if any(not 0 < _finite(b) - _finite(a) <= 50 for a, b in pairwise(pts)):
        return None

    def edge(counts, bright, dark, tail):
        hits = []
        for i in range(5, len(counts) - 8):
            before = counts[i - 5 : i + 1]
            after = counts[i + 1 : i + 9]
            if (
                min(before) >= bright
                and after[0] <= dark
                and max(after) <= tail
                and sum(v <= dark for v in after) >= 6
                and median(after) <= median(before) / 5
                and not any(v >= bright for v in counts[i + 9 :])
            ):
                hits.append((pts[i], pts[i + 1]))
        return hits[0] if len(hits) == 1 else None

    marker = edge(yellow, 6, 2, 4)
    digits = edge(timer, 100, 20, 20)
    if not marker or not digits:
        return None
    lo = max(marker[0], digits[0])
    hi = min(marker[1], digits[1])
    return dict(
        marker=marker,
        digits=digits,
        reason="corroborated" if lo <= hi else "conflict",
        event_ms=(lo + hi) / 2 if lo <= hi else None,
    )


def repeated_banner_window(raw, feed, rnd):
    """Test first named reports against independent, sustained portrait losses.

    Repeated killfeed reads often linger for several seconds. Require a unique
    replay victim, full roster coverage of the kills and tight agreement among
    the first reports. Only the span covered by portrait losses can be returned.
    """
    roster = {
        p["player_uid"].rsplit("-", 1)[-1]: p["player_uid"] for p in raw["roster"]
    }
    if len(roster) != len(raw["roster"]):
        return None
    times = {}
    for e in rnd["events"]:
        if e["type"] != "kill":
            continue
        uid = roster.get(str(e["targetId"]))
        if not uid or uid in times:
            return None
        times[uid] = _finite(e["t"])
    if (
        len(times) < 4
        or len(set(times.values())) != len(times)
        or len(feed["events"]) <= len(times)
    ):
        return None
    if fit_clock(rnd["events"], feed["events"]).reason != "insufficient_unique_victims":
        return None
    first = {}
    for e in feed["events"]:
        uid = e["player_uid"]
        if uid not in times or e.get("source") != "named_opponent_killfeed":
            return None
        t = _finite(e["video_ms"])
        first[uid] = min(first.get(uid, t), t)
    if first.keys() != times.keys():
        return None
    offsets = [first[uid] - t for uid, t in times.items()]
    if max(offsets) - min(offsets) > 180:
        return None
    seed = min(offsets)
    frames = raw["frames"]
    for grid in (frames, raw["observations"]):
        if (
            not grid
            or any(f["round_uid"] != feed["round_uid"] for f in grid)
            or any(
                _finite(b["video_ms"]) <= _finite(a["video_ms"])
                for a, b in pairwise(grid)
            )
        ):
            raise ValueError("Inconsistent observation grid")
    invalid = [
        f["video_ms"]
        for i, f in enumerate(frames)
        if not valid_minimap_frame(f)
        or (i and f["video_ms"] - frames[i - 1]["video_ms"] > 180)
    ]
    witnesses = {}
    for uid, t in times.items():
        dt = _loss(raw["observations"], invalid, uid, t + seed)
        if dt is not None:
            witnesses[t] = dt
    if len(witnesses) < 3 or len(witnesses) * 2 <= len(times):
        return None
    lo = min(witnesses)
    hi = max(witnesses)
    votes = list(witnesses.values())
    offset = seed + median(votes)
    if (
        max(votes) - min(votes) > 75
        or hi - lo < 2000
        or not 0 <= seed - offset <= 350
        or not _continuous(frames, lo + offset, hi + offset)
    ):
        return None
    action = rnd.get("freezetimeEndT")
    if action is None or not 0 <= _finite(action) <= lo:
        return None
    return EventWindow("repeated_banners", offset, action, lo, hi)


def adjust(raw, feed, rnd, receipt):
    """Keep the calibrated shift and add only independently supported event time."""
    result = dict(receipt["calibrated_timing"])
    if receipt["timing"]["baseline"] or result.get("event_window"):
        return result
    if (
        not raw["frames"]
        or feed["round_uid"] != raw["frames"][0]["round_uid"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
    ):
        raise ValueError("Unmatched clock capture")
    window = repeated_banner_window(raw, feed, rnd)
    if window:
        result.update(reason="event_only", event_window=asdict(window))
    return result
