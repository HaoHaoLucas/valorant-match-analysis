"""Piecewise mappings explicitly exclude replays, missing video and pauses."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class Segment:
    video_start_ms: float
    video_end_ms: float
    action_start_ms: float
    action_end_ms: float
    error_ms: float
    kind: str = "live"
    # ``error_ms`` remains the conservative end-to-end uncertainty used by
    # existing consumers.  These fields expose the two parts separately so a
    # reviewed clock fit does not get mistaken for a verified gameplay event
    # boundary.  Older configs omit them and continue to validate unchanged.
    clock_fit_error_ms: float | None = None
    latency_uncertainty_ms: float | None = None
    alignment_source: str | None = None

    def __post_init__(self):
        values = [self.video_start_ms, self.video_end_ms, self.action_start_ms, self.action_end_ms, self.error_ms]
        optional = [v for v in (self.clock_fit_error_ms, self.latency_uncertainty_ms) if v is not None]
        values.extend(optional)
        if not all(isfinite(v) for v in values) or self.video_start_ms < 0 or self.video_end_ms <= self.video_start_ms or self.error_ms < 0:
            raise ValueError("Invalid alignment bounds")
        if self.kind not in {"live", "pause", "replay", "missing"}:
            raise ValueError("Unknown alignment segment kind")
        if self.kind == "live" and self.action_end_ms <= self.action_start_ms:
            raise ValueError("Live action clock must move forwards")
        if self.clock_fit_error_ms is not None and self.clock_fit_error_ms < 0:
            raise ValueError("Clock fit error must be non-negative")
        if self.latency_uncertainty_ms is not None and self.latency_uncertainty_ms < 0:
            raise ValueError("Latency uncertainty must be non-negative")
        if (self.clock_fit_error_ms is not None and self.latency_uncertainty_ms is not None
                and self.clock_fit_error_ms + self.latency_uncertainty_ms > self.error_ms + 1e-6):
            raise ValueError("Segment uncertainty components exceed total error")

    def action_time(self, video_ms: float) -> float | None:
        if self.kind != "live" or not self.video_start_ms <= video_ms < self.video_end_ms:
            return None
        ratio = (video_ms - self.video_start_ms) / (self.video_end_ms - self.video_start_ms)
        return self.action_start_ms + ratio * (self.action_end_ms - self.action_start_ms)


def segments_from(rows: list[dict]) -> list[Segment]:
    result = sorted((Segment(**row) for row in rows), key=lambda s: s.video_start_ms)
    if any(a.video_end_ms > b.video_start_ms for a, b in zip(result, result[1:])):
        raise ValueError("Video alignment segments overlap")
    live = [s for s in result if s.kind == "live"]
    if any(a.action_end_ms > b.action_start_ms for a, b in zip(live, live[1:])):
        raise ValueError("Duplicate/reversed live action ranges; classify inserted replays explicitly")
    return result


def map_time(segments: list[Segment], video_ms: float) -> tuple[float, float] | None:
    for segment in segments:
        action = segment.action_time(video_ms)
        if action is not None:
            return action, segment.error_ms
    return None


def inverse_map_time(segments: list[Segment], action_ms: float) -> tuple[float, float] | None:
    """Map an action-clock time back to video PTS, only for one live segment.

    Both domains use half-open intervals. If malformed/overlapping live ranges
    make the inverse ambiguous, return None rather than guessing or extrapolating.
    """
    if not isfinite(action_ms):
        return None
    matches = []
    for segment in segments:
        if segment.kind != "live" or not segment.action_start_ms <= action_ms < segment.action_end_ms:
            continue
        ratio = (action_ms - segment.action_start_ms) / (segment.action_end_ms - segment.action_start_ms)
        video_ms = segment.video_start_ms + ratio * (segment.video_end_ms - segment.video_start_ms)
        if segment.video_start_ms <= video_ms < segment.video_end_ms:
            matches.append((video_ms, segment.error_ms))
    return matches[0] if len(matches) == 1 else None


def same_live_segment(segments: list[Segment], first_ms: float, second_ms: float) -> bool:
    lo, hi = sorted((first_ms, second_ms))
    return any(s.kind == "live" and s.video_start_ms <= lo and hi < s.video_end_ms
               for s in segments)


def nonlive_frame(frame):
    # Both the decoder and a later validity pass can identify a replay.
    # An explicit veto from either source survives a stale live flag.
    return any(flags.get('broadcast_replay')
               or flags.get('clock_span_kind') not in (None, 'live')
               for flags in (frame, frame.get('validity', {})))


def valid_minimap_frame(frame):
    flags = frame.get('validity', {})
    return (frame.get('view_valid') is True and not nonlive_frame(frame)
            and not frame.get('cut') and not flags.get('cut')
            and frame.get('layout_valid') is not False
            and frame.get('registration_valid') is not False
            and flags.get('layout_valid') is not False
            and flags.get('registration_valid') is not False)


class AmbiguousClockShift(ValueError):
    """A proposed offset would assign the same action time to multiple live spans."""


def shift_live_clock(segments: list[Segment], shift_ms: float) -> list[Segment]:
    """A HUD delay changes the action estimate, never the PTS of a live/cut boundary."""
    if not isfinite(shift_ms):
        raise ValueError("Clock shift must be finite")
    if not shift_ms:
        return segments
    result = []
    for s in segments:
        if s.kind == "live":
            rate = (s.action_end_ms - s.action_start_ms) / (s.video_end_ms - s.video_start_ms)
            s = replace(s, action_start_ms=s.action_start_ms-rate*shift_ms,
                        action_end_ms=s.action_end_ms-rate*shift_ms)
        result.append(s)
    live = [s for s in result if s.kind == "live"]
    if any(a.action_end_ms > b.action_start_ms for a, b in zip(live, live[1:])):
        raise AmbiguousClockShift("Clock shift makes live action ranges ambiguous")
    return result


def refinement_windows(times: list[float], start: float, end: float, pad: float = 250) -> list[tuple[float, float]]:
    windows = sorted((max(start, t-pad), min(end, t+pad)) for t in times if start <= t <= end)
    merged: list[tuple[float, float]] = []
    for a, b in windows:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        elif b > a:
            merged.append((a, b))
    return merged
