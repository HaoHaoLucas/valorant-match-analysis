"""Optional killfeed-onset clocks for offline replay alignment.

The evidence pass reads video only. Matching consumes replay kill identities and
timestamps, without positions or a fitted per-round latency. It never rewrites
the original OCR feed or the resulting player life states.
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise

from .alignment import nonlive_frame, valid_minimap_frame
from .trajectory_clock import (
    MAX_FRAME_ERROR_MS,
    ClockFit,
    FrameIndex,
    _finite,
    _fit_pairs,
)


@dataclass(frozen=True)
class Banner:
    """One independent name confirmation, with every source fragment retained."""

    player_uid: str
    event_indices: tuple[int, ...]
    anchor_index: int
    original_ms: float
    first_read_ms: float
    confirmation_ms: float
    last_seen_ms: float
    previous_ms: float | None
    onset_ms: float | None
    reason: str | None


@dataclass(frozen=True)
class BannerEvidence:
    media_sha256: str
    asset_id: str
    round_uid: str
    episodes: tuple[Banner, ...]

    @property
    def feed(self):
        """Clock-only input for observe_clock and portrait_gaps."""
        events = [
            dict(
                player_uid=b.player_uid,
                video_ms=b.onset_ms,
                source="named_opponent_killfeed",
            )
            for b in self.episodes
            if b.reason is None
        ]
        return dict(asset_id=self.asset_id, round_uid=self.round_uid, events=events)


def _banner(row, events, pts, frames, replays):
    indices = tuple(row["event_indices"])
    if not indices or any(
        type(i) is not int or not 0 <= i < len(events) for i in indices
    ):
        raise ValueError("Unknown banner read")
    group = [events[i] for i in indices]
    uid = row["player_uid"]
    if any(e["player_uid"] != uid for e in group):
        raise ValueError("A banner cannot merge different victims")
    if any(len(e.get("readings", ())) < 2 for e in group):
        raise ValueError("Expected two original banner readings")
    original = min(_finite(e["video_ms"]) for e in group)
    # banner_episodes groups only paths that independently reached the same
    # onset. Use the earliest such path through its own confirmation only.
    # Later fragments cannot repair a failed confirmation or add time votes.
    anchor = min(
        indices, key=lambda i: (_finite(events[i]["readings"][0]["video_ms"]), i)
    )
    event = events[anchor]
    first, end = (_finite(r["video_ms"]) for r in event["readings"][:2])
    last = max(_finite(e["last_seen_ms"]) for e in group)
    if original != _finite(row["original_ms"]) or first != _finite(
        row["first_read_ms"]
    ):
        raise ValueError("Banner read does not refer to the source event")
    reason = row["reason"]
    previous, onset = row["previous_ms"], row["onset_ms"]
    for value in (previous, onset):
        if value is not None:
            _finite(value)
    if reason is not None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("Expected a reason for a rejected banner")
    elif any(e.get("source") != "named_opponent_killfeed" for e in group):
        reason = "unnamed_banner"
    else:
        i = pts.get(previous)
        j = pts.get(onset)
        if (
            i is None
            or i + 1 != j
            or first not in pts
            or end not in pts
            or not onset <= first < end <= event["last_seen_ms"]
            or any(r.get("player_uid", uid) != uid for r in event["readings"][:2])
        ):
            raise ValueError("Expected a native onset bracket and confirmed victim")
        window = frames[i : pts[end] + 1]
        # A failed minimap registration after the transition is not itself a
        # HUD discontinuity. A cut, replay or missing native interval is.
        if (
            not all(map(valid_minimap_frame, window[:2]))
            or any(a <= end and previous < b for a, b in replays)
            or any(
                nonlive_frame(f) or f.get("cut") or f.get("validity", {}).get("cut")
                for f in window[2:]
            )
            or any(
                b["video_ms"] - a["video_ms"] > MAX_FRAME_ERROR_MS
                for a, b in pairwise(window)
            )
        ):
            reason = "interrupted_banner"
    return Banner(
        uid,
        indices,
        anchor,
        event["video_ms"],
        first,
        end,
        last,
        previous,
        onset,
        reason,
    )


def banner_evidence(raw, episodes):
    """Verify the video-only partition before consulting any replay events."""
    feed = raw["killfeed_evidence"]
    provenance = raw["provenance"]
    media = provenance["media_sha256"]
    key = feed["round_uid"]
    frames = raw["frames"]
    events = feed["events"]
    roster = {p["player_uid"] for p in raw["roster"]}
    mid, _, _ = key.rpartition("-r")
    if (
        not media
        or not mid
        or mid != raw["map_uid"]
        or len(roster) != len(raw["roster"])
        or any(uid.rpartition("-")[0] != mid for uid in roster)
        or not frames
        or provenance.get("matched_replay_positions_used") is not False
        or provenance.get("timeline_producer", {}).get("matched_replay_positions_used")
        or feed["asset_id"] != raw["asset_id"]
        or any(f["round_uid"] != key for f in frames)
        or any(
            e["player_uid"] not in roster or e.get("round_uid", key) != key
            for e in events
        )
    ):
        raise ValueError("Unmatched or assisted banner capture")
    pts = {t: i for i, t in enumerate(FrameIndex(frames).times)}
    replays = raw.get("broadcast_replay_intervals_ms", ())
    banners = tuple(_banner(row, events, pts, frames, replays) for row in episodes)
    if sorted(i for b in banners for i in b.event_indices) != list(range(len(events))):
        raise ValueError("Banner episodes must partition the source reads")
    return BannerEvidence(media, raw["asset_id"], key, banners)


@dataclass(frozen=True)
class BannerMatch:
    t: float
    attacker: str | None
    banner: Banner


@dataclass(frozen=True)
class BannerClock:
    evidence: BannerEvidence
    fit: ClockFit
    matches: tuple[BannerMatch, ...]
    rejected: tuple[tuple[str, str], ...]

    def guarded_fit(self, action_ms, observed):
        """Require the original countdown guard on this exact observation."""
        if (
            observed.media_sha256 != self.evidence.media_sha256
            or observed.round_uid != self.evidence.round_uid
            or observed.policy != self.fit.policy
            or observed.appearances
            != tuple(
                (b.player_uid, b.onset_ms)
                for b in self.evidence.episodes
                if b.reason is None
            )
        ):
            raise ValueError("Countdown and banner evidence disagree")
        fit = observed._guard(action_ms, self.fit)
        if not fit.reason and any(v in observed.blocked_pts for _, v in fit.inliers):
            return replace(fit, reason="interrupted_banner")
        return fit


def _match_reason(kills, banners):
    if len(kills) != len(banners):
        return "unmatched_lifetimes"
    if any(b.reason is not None for b in banners):
        return "unresolved_onset"
    if len(kills) > 1 and (
        any(a["t"] == b["t"] for a, b in pairwise(kills))
        or any(a.last_seen_ms >= b.onset_ms for a, b in pairwise(banners))
    ):
        return "ambiguous_lifetimes"
    return None


def fit_banner_clock(events, evidence, policy):
    """Match complete, disjoint lifetimes per victim in their observed order."""
    deaths = defaultdict(list)
    seen = defaultdict(list)
    for e in events:
        if e["type"] == "kill":
            _finite(e["t"])
            deaths[str(e["targetId"])].append(e)
    for banner in evidence.episodes:
        pid = banner.player_uid.rsplit("-", 1)[-1]
        seen[pid].append(banner)

    matches, rejected = [], []
    for pid in sorted(deaths.keys() | seen.keys()):
        kills = sorted(deaths[pid], key=lambda e: e["t"])
        banners = sorted(seen[pid], key=lambda b: b.first_read_ms)
        reason = _match_reason(kills, banners)
        if reason:
            rejected.append((pid, reason))
            continue
        for kill, banner in zip(kills, banners, strict=True):
            actor = kill.get("actorId")
            matches.append(
                BannerMatch(
                    kill["t"], str(actor) if actor is not None else None, banner
                )
            )

    pairs = tuple((m.t, m.banner.onset_ms) for m in matches)
    fit = _fit_pairs(pairs, policy, group_simultaneous=True)
    if not fit.reason:
        victims = {
            m.banner.player_uid
            for m in matches
            if (m.t, m.banner.onset_ms) in fit.inliers
        }
        # A resurrection or a simultaneous burst does not supply independent
        # support. Preserve the original pair majority as well.
        if len(victims) < 2:
            fit = replace(fit, reason="insufficient_unique_victims")
        elif len({v for _, v in fit.inliers}) < 2:
            fit = replace(fit, reason="insufficient_video_span")
        elif 2 * len(fit.inliers) <= len(pairs) or (
            2 * len({t for t, _ in fit.inliers}) <= len({t for t, _ in pairs})
        ):
            fit = replace(fit, reason="minority_feed_support")
    return BannerClock(evidence, fit, tuple(matches), tuple(rejected))
