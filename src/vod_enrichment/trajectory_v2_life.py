"""V2 position availability after a positive death reading on the broadcast."""

import math

from .trajectory_route_appearance import valid
from .trajectory_v2 import SPEED


def _portrait_returns(frames, slot):
    """Backdate a sustained, unambiguous native portrait to its first measurement."""
    starts = set()
    first = last = xy = None
    for frame in frames:
        p = frame["players"][slot]
        t = frame["video_ms"]
        if (
            not valid(frame)
            or frame.get("validity", {}).get("broadcast_replay")
            or p["life_state"] == "dead"
            or p.get("break_before")
            or last is not None
            and t - last > 250
        ):
            first = last = xy = None
        if (
            p["position_source"] != "observed"
            or p["identity_status"] != "assigned"
            or p.get("method") != "v2_track_assignment"
            or not valid(frame)
            or frame.get("validity", {}).get("broadcast_replay")
        ):
            continue
        if first is None or math.dist(p["position"], xy) > 1 + SPEED * (t - last):
            first = t
        last, xy = t, p["position"]
        if last - first >= 400:
            starts.add(first)
    return starts


def guard_unknown_positions(routes):
    """A dead HUD sample ends spatial support even when later life is unknown."""
    frames = routes["frames"]
    removed = 0
    for slot in range(len(routes["roster"])):
        returns = _portrait_returns(frames, slot)
        pending = False
        last_life = dead_since = last_dead = None
        for f in frames:
            p = f["players"][slot]
            segment = p.get("life_segment_id")
            visible = valid(f) and not f.get("validity", {}).get("broadcast_replay")
            if visible and p["life_state"] == "dead":
                t = f["video_ms"]
                if last_dead is None or t - last_dead > 250:
                    dead_since = t
                last_dead = t
                pending |= t - dead_since >= 120
            elif visible and (
                p["life_state"] == "alive"
                or f["video_ms"] in returns
                or segment
                and last_life
                and segment != last_life
            ):
                if pending:
                    p["break_before"] = True
                pending = False
            if not visible or p["life_state"] != "dead":
                last_dead = None
            if segment:
                last_life = segment
            if pending and p["life_state"] == "unknown":
                removed += p.get("position") is not None
                for field in (
                    "support_ids",
                    "identity_support_ids",
                    "native_neighbor_ids",
                    "identity_candidates",
                    "position_candidates",
                    "uncertainty",
                    "conditional_alive",
                ):
                    p.pop(field, None)
                p.update(
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    observation_ids=[],
                    method="awaiting_visual_return",
                    break_before=True,
                )
    return removed
