"""Check native-frame continuity before following the full snapshot phase.

The ordinary clock never needs video coordinates. The optional check here
uses only the original video tracks and their own detections. It cannot
change a player's position, identity, presence or life state.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import MAX_FRAME_ERROR_MS, FrameIndex
from src.vod_enrichment.trajectory_team_paths import valid_point

from .physical_paths import _SPEED
from .recovery_guards import portrait_evidence

_NEAR_MS = 250
_SOURCES = ("observed", "tracked", "interpolated")


@dataclass(frozen=True)
class MotionSupport:
    index: FrameIndex
    protected: frozenset[float]
    # Item i verifies the edge ending at native frame i.
    links: tuple[bool, ...]

    def refine(self, old, target, partial, protected):
        """Prefer a closer frame along a verified path, resolving ties by PTS."""
        if old in protected or target == old:
            return partial
        times = self.index.times
        i = bisect_left(times, old)
        step = 1 if target > old else -1
        while 0 <= (j := i + step) < len(times):
            if (
                abs(times[j] - old) > MAX_FRAME_ERROR_MS
                or times[j] in protected
                or not self.links[max(i, j)]
            ):
                break
            if step * (times[j] - target) >= 0:
                # A midpoint belongs to the later native frame.
                i = bisect_left(times, self.index.nearest(target)["video_ms"])
                break
            i = j
        return min((times[i], partial), key=lambda t: (abs(t - target), -t))


def _barriers(raw, index, protected):
    blocked = set(protected)
    times = index.times
    for lo, hi in raw.get("broadcast_replay_intervals_ms", ()):
        a, b = bisect_left(times, lo), bisect_right(times, hi)
        if times and hi >= times[0] and lo <= times[-1]:
            blocked.update(times[max(0, a - 1) : b + 1])
    for tick in raw.get("observations", ()):
        if (
            not index.frames
            or tick.get("round_uid", index.frames[0]["round_uid"])
            != index.frames[0]["round_uid"]
        ):
            raise ValueError("Mismatched observation round in phase evidence")
        if not valid_minimap_frame(tick):
            t = tick["video_ms"]
            # A cut can also be stamped between decoded frames.
            i = bisect_left(times, t)
            if i < len(times) and times[i] == t:
                blocked.add(t)
            elif 0 < i < len(times):
                blocked.update(times[i - 1 : i + 1])
    for key in ("visual_relocations", "possible_visual_relocations"):
        for event in raw.get(key, ()):
            end = event["video_ms"]
            start = event.get("previous_video_ms", end)
            a, b = bisect_left(times, start), bisect_right(times, end)
            blocked.update(times[max(0, a - 1) : b + 1])
    return blocked


def _witness(ev, t, uid, player, native, owners):
    if player.get("method") != "v2_track_assignment" or player["life_state"] == "dead":
        return None
    ids = _ids(player)
    if len(ids) != 1:
        return None
    oid = ids[0]
    # The raw stream can lack an assignment. Never override a different one.
    raw_ids = native.get("observation_ids") or ()
    if (
        not oid
        or owners.get(oid) != {uid}
        or raw_ids
        and tuple(raw_ids) != (oid,)
        or not ev.allows(t, oid, uid)
    ):
        return None
    detection = ev.detection(t, oid)
    xy = detection.get("center_plot")
    if detection.get("shared_uids") or not valid_point(xy):
        return None
    for p in (player, native):
        if p is native and not raw_ids and p.get("position") is None:
            continue
        if not valid_point(p.get("position")) or dist(p["position"], xy) > 1e-6:
            return None
    return oid


def _signature(frame):
    return tuple(
        (p["player_uid"], p["life_state"], p.get("life_segment_id"))
        for p in frame["players"]
    )


def _assigned(p):
    return p.get("identity_status") == "assigned" and p["position_source"] in _SOURCES


def _ids(p):
    if p.get("method") == "v2_bracket" and p["position_source"] == "interpolated":
        return p.get("support_ids") or ()
    if p.get("method") == "v2_track_assignment" and p["position_source"] in (
        "observed",
        "tracked",
    ):
        return p.get("observation_ids") or ()
    return ()


def _link(a, b, ta, tb, segment, claims):
    assigned = False
    for uid, p in a.items():
        q = b[uid]
        if p["life_state"] not in ("alive", "unknown", "dead"):
            return False
        old = p.get("position_source")
        new = q.get("position_source")
        if (old is None) != (new is None):
            return False
        if old is None or p["life_state"] == "dead":
            continue
        if not valid_point(p.get("position")) or not valid_point(q.get("position")):
            return False
        delta = dist(p["position"], q["position"])
        if delta > _SPEED * (tb - ta) + 1e-8:
            return False
        if _assigned(p) and _assigned(q):
            assigned = True
            continue
        if any(
            r.get("identity_status") not in ("assigned", "ambiguous")
            or (r.get("identity_candidates") and uid not in r["identity_candidates"])
            for r in (p, q)
        ):
            return False
        if not delta and old == new and p.get("method") == q.get("method"):
            continue
        # A moving uncertain track must share a nearby, uniquely owned
        # detection between its two ends. Never use a teammate's track.
        if not any(
            oid in _ids(q)
            and (t := claims.get((segment, uid, oid))) is not None
            and max(abs(t - ta), abs(t - tb)) <= _NEAR_MS
            for oid in _ids(p)
        ):
            return False
    return assigned


def prepare(index, raw, route, protected):
    if index.frames is not route["frames"]:
        raise ValueError("Motion evidence needs the original route index")
    evidence = portrait_evidence(raw)
    roster = set(evidence.teams)
    if (
        not roster
        or len(roster) != len(raw["roster"])
        or route["roster"] != raw["roster"]
    ):
        raise ValueError("Expected a distinct motion roster")
    blocked = _barriers(raw, index, protected)
    rows, segments, claims = [], [], {}
    previous = None
    segment = 0
    for i, (native, frame) in enumerate(zip(raw["frames"], index.frames, strict=True)):
        t = index.times[i]
        row = {p["player_uid"]: p for p in frame["players"]}
        original = {p["player_uid"]: p for p in native["players"]}
        if any(
            r.keys() != roster or len(f["players"]) != len(roster)
            for r, f in ((row, frame), (original, native))
        ):
            raise ValueError("Mismatched motion roster")
        signature = (_signature(native), _signature(frame))
        if (
            not valid_minimap_frame(native)
            or not valid_minimap_frame(frame)
            or any(
                original[uid]["life_state"] != p["life_state"] for uid, p in row.items()
            )
            or any(
                p.get("break_before") or p.get("boundary_reason")
                for players in (original, row)
                for p in players.values()
            )
        ):
            blocked.add(t)
        if i and (signature != previous or t - index.times[i - 1] > MAX_FRAME_ERROR_MS):
            blocked.update(index.times[i - 1 : i + 1])
        if t in blocked or (i and index.times[i - 1] in blocked):
            segment += 1
        segments.append(segment)
        previous = signature
        rows.append(row)
        if t in blocked:
            continue
        owners = {}
        for players in (original, row):
            for uid, p in players.items():
                for oid in p.get("observation_ids") or ():
                    owners.setdefault(oid, set()).add(uid)
        for uid, p in row.items():
            oid = _witness(evidence, t, uid, p, original[uid], owners)
            if oid is not None:
                claims[segment, uid, oid] = t
    claims = {key: t for key, t in claims.items() if t not in blocked}
    links = tuple(
        i > 0
        and index.times[i - 1] not in blocked
        and t not in blocked
        and _link(rows[i - 1], rows[i], index.times[i - 1], t, segments[i], claims)
        for i, t in enumerate(index.times)
    )
    return MotionSupport(index, frozenset(blocked), links)
