"""Reject template matches that independently observed opponents already account for."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_portrait_sequences import _epochs
from .trajectory_route_long_overlaps import _continuous_cut


def _flanks(readings, t):
    a = bisect_left(readings, t, key=lambda x: x[0]) - 1
    b = bisect_right(readings, t, key=lambda x: x[0])
    if a >= 0 and b < len(readings):
        return readings[a], readings[b]


def _detour(own, readings, xy, diameter):
    left, right = own
    separation = math.dist(left[1], right[1])
    distances = [math.dist(xy, p[1]) for p in own]
    if min(distances) < 3 * diameter:
        return False
    if separation <= 2 * diameter:
        return True
    # Moving endpoints can also rule out a distant template claim. Confirm each
    # endpoint independently and require a substantial detour via the match.
    a = bisect_left(readings, left[0], key=lambda p: p[0]) - 1
    b = bisect_right(readings, right[0], key=lambda p: p[0])
    return (
        sum(distances) > 3 * separation
        and a >= 0
        and b < len(readings)
        and all(
            abs(p[0] - q[0]) <= 650 and math.dist(p[1], q[1]) < diameter
            for p, q in ((left, readings[a]), (right, readings[b]))
        )
    )


def _rival_match(other, t, xy, diameter):
    a, b = other
    if all(
        abs(at - t) <= 320 and math.dist(pos, xy) <= 0.55 * diameter
        for at, pos, _ in other
    ):
        return "direct"
    if b[0] - a[0] > 650 or math.dist(a[1], b[1]) > diameter:
        return None
    w = (t - a[0]) / (b[0] - a[0])
    expected = [x + w * (y - x) for x, y in zip(a[1], b[1])]
    if math.dist(expected, xy) <= 0.15 * diameter:
        return "between"


def _witnessed_span(frames, times, uid, first, last, diameter):
    life_ids = set()
    cuts = 0
    for i in range(bisect_left(times, first), bisect_right(times, last)):
        frame = frames[i]
        p = next(p for p in frame["players"] if p["player_uid"] == uid)
        if (
            p.get("life_state") == "dead"
            or p.get("verified_displacement")
            or p.get("break_before")
        ):
            return False
        if p.get("life_segment_id"):
            life_ids.add(p["life_segment_id"])
        if not valid(frame):
            cuts += 1
            if cuts > 1 or not _continuous_cut(frames, times, i, uid, diameter):
                return False
    return cuts == 1 and len(life_ids) <= 1


def filter_evidence(bundle, source, evidence):
    """Release the template's identity claim only. Keep every underlying detector reading."""
    rect = (source.get("registration") or {}).get("rect")
    if not rect or not source.get("avatar_diameter_px") or not evidence.get("frames"):
        return evidence, []
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    by_agent = defaultdict(list)
    for p in bundle["roster"]:
        if p.get("agent") and p.get("team_uid"):
            by_agent[p["agent"]].append(p)
    rivals = {}
    for players in by_agent.values():
        if len(players) == 2 and players[0]["team_uid"] != players[1]["team_uid"]:
            a, b = [p["player_uid"] for p in players]
            rivals[a] = b
            rivals[b] = a
    if not rivals:
        return evidence, []
    frames = bundle["frames"]
    epochs = _epochs(frames, set(rivals))
    times = [f["video_ms"] for f in frames]
    continuity = {}
    direct = set()
    readings = defaultdict(list)
    for f in frames:
        if not valid(f):
            continue
        owners = Counter(k for p in f["players"] for k in p.get("observation_ids", ()))
        for p in f["players"]:
            if (
                p["player_uid"] in rivals
                and named_root(p)
                and len(p["observation_ids"]) == 1
                and owners[p["observation_ids"][0]] == 1
            ):
                direct.add((f["video_ms"], p["player_uid"]))
                readings[p["player_uid"]].append(
                    (f["video_ms"], p["position"], p["observation_ids"][0])
                )
    candidates = defaultdict(list)
    for i, row in enumerate(evidence["frames"]):
        t = row["video_ms"]
        for uid, match in row["matches"].items():
            opp = rivals.get(uid)
            if (
                not opp
                or (t, uid) in direct
                or not match.get("position")
                or (t, uid) not in epochs
                or (t, opp) not in epochs
            ):
                continue
            own = _flanks(readings[uid], t)
            other = _flanks(readings[opp], t)
            if not own or not other:
                continue
            xy = match["position"]
            if own[1][0] - own[0][0] > 15000 or not _detour(
                own, readings[uid], xy, diameter
            ):
                continue
            if any(epochs.get((at, uid)) != epochs[t, uid] for at, _, _ in own):
                span = (uid, own[0][0], own[1][0])
                if span not in continuity:
                    continuity[span] = _witnessed_span(frames, times, *span, diameter)
                if not continuity[span]:
                    continue
            ownership = _rival_match(other, t, xy, diameter)
            if not ownership or any(
                epochs.get((at, opp)) != epochs[t, opp] for at, _, _ in other
            ):
                continue
            candidates[uid, opp, own[0][2], own[1][2]].append((i, t, ownership, other))
    remove = defaultdict(set)
    audit = []
    for (uid, opp, left, right), rows in candidates.items():
        start = 0
        for stop in range(1, len(rows) + 1):
            if stop < len(rows) and rows[stop][1] - rows[stop - 1][1] <= 450:
                continue
            group = rows[start:stop]
            start = stop
            ids = {key for _, _, _, other in group for _, _, key in other}
            if (
                sum(kind == "direct" for _, _, kind, _ in group) < 3
                or group[-1][1] - group[0][1] < 160
                or len(ids) < 3
            ):
                continue
            for i, _, _, _ in group:
                remove[i].add(uid)
            audit.append(
                dict(
                    player_uid=uid,
                    opponent_uid=opp,
                    observations=sorted(ids),
                    flanking_observation_ids=[left, right],
                    first_ms=group[0][1],
                    last_ms=group[-1][1],
                    released_matches=len(group),
                )
            )
    if not audit:
        return evidence, []
    updated = list(evidence["frames"])
    for i, uids in remove.items():
        row = updated[i]
        updated[i] = dict(
            row,
            matches={uid: m for uid, m in row["matches"].items() if uid not in uids},
        )
    return dict(evidence, frames=updated), audit
