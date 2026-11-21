"""Verify displaced opening holds and stationary shared passages against nearby minimap detections."""

from bisect import bisect_left, bisect_right
from itertools import pairwise, groupby
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_overlap import _apply as connect_knots
from .trajectory_route_visible_gaps import _spans
from .trajectory_routes import SPEED, _estimate


def _editable(p):
    return (
        p.get("identity_status") == "ambiguous"
        and p.get("position") is not None
        and p.get("position_source") in ("prior_only", "group_shared", "interpolated")
        and not p.get("observation_ids")
        and not (p.get("provenance") or {}).get("human_confirmed")
        and p.get("method") != "visible_team_region"
    )


def _region(rows, xy, team, diameter, radius):
    nearby = [(pos, key, side) for pos, key, side in rows if math.dist(pos, xy) <= radius]
    if not nearby or any(side is not None and side != team for _, _, side in nearby):
        return
    # The group must be compact and have a confirmed team. Uncolored detections
    # can contribute its geometry only when there is no alternative group here.
    if not any(side == team for _, _, side in nearby):
        return
    if len({tuple(pos) for pos, _, _ in nearby}) < 2:
        return
    if any(math.dist(p, q) > 1.25 * diameter for p, _, _ in nearby for q, _, _ in nearby):
        return
    return [sum(v[0][j] for v in nearby) / len(nearby) for j in (0, 1)], [v[1] for v in nearby]


def _verify(seq, times, indices, rows, left, right, named, team, diameter, surface, *, opening):
    if right <= left + 1 or any(seq[i].get("position") is None for i in (left, right)):
        return
    knots = {}
    votes = []
    seen_ids = set()
    a, b = seq[named[0]]["position"], seq[named[-1]]["position"]
    for i in indices[bisect_left(indices, left) : bisect_right(indices, right)]:
        weight = (times[i] - times[named[0]]) / max(1, times[named[-1]] - times[named[0]])
        expected = seq[left]["position"] if opening else [x + weight * (y - x) for x, y in zip(a, b)]
        candidates = rows[i]
        region = _region(candidates, expected, team, diameter, diameter * (2.1 if opening else 0.9))
        if region is None:
            continue
        pos, ids = region
        if opening and math.dist(pos, b) > 2.5 * diameter:
            continue
        if not seen_ids.isdisjoint(ids):
            continue
        seen_ids.update(ids)
        knots[i] = region
        nearest = min(math.dist(p, seq[i]["position"]) for p, _, _ in candidates)
        if nearest > 0.70 * diameter and math.dist(pos, seq[i]["position"]) > diameter:
            votes.append(i)
    if len(votes) < 3:
        return
    if any(
        times[y] - times[x] > 650 or math.dist(knots[x][0], knots[y][0]) > SPEED * (times[y] - times[x])
        for x, y in pairwise(knots)
    ):
        return
    updates = _connect(seq, times, left, right, knots, opening, surface)
    matched = {i for i, xy, ids in updates if i in knots and math.dist(xy, knots[i][0]) < 0.01}
    accepted = [i for i in votes if i in matched]
    if not any(times[c] - times[a] <= 650 for a, c in zip(accepted, accepted[2:])):
        return
    _store(seq, times, updates, named, diameter)


def _connect(seq, times, left, right, knots, open_left, surface):
    if not open_left:
        return connect_knots(times, seq, knots, left, right, SPEED, surface)
    first = next(iter(knots))
    if times[first] - times[left] > 250 or times[right] - times[next(reversed(knots))] > 850:
        return []
    # The first frame after a break can take the first measured region. The
    # exit into the existing track remains a fixed endpoint.
    point, ids = knots[first]
    states = [dict(position=point), *seq[left : right + 1]]
    timeline = [times[left] - 1, *times[left : right + 1]]
    shifted = {i - left + 1: v for i, v in knots.items()}
    shifted[1] = point, ids
    updates = [
        (i + left - 1, xy, evidence)
        for i, xy, evidence in connect_knots(
            timeline, states, shifted, 0, len(states) - 1, SPEED, surface
        )
    ]
    return updates if updates and math.dist(updates[0][1], point) < 0.01 else []


def _store(seq, times, updates, named, diameter, companion=None):
    supports = [
        dict(
            video_ms=times[i],
            source=seq[i]["position_source"],
            observation_ids=list(seq[i].get("observation_ids") or []),
        )
        for i in sorted(set(named))
    ]
    if companion:
        for row in supports:
            row["companion_uid"] = companion
    for i, xy, ids in updates:
        if not ids:
            continue
        _estimate(
            seq[i],
            xy,
            "prior_only",
            "visible_team_region",
            diameter + SPEED * min(abs(times[i] - times[j]) for j in named),
            supports,
        )
        seq[i]["group_evidence_ids"] = ids
        seq[i]["identity_candidates"] = sorted((seq[i]["player_uid"], companion)) if companion else []
        for key in ("motion_model", "velocity_bridge_index"):
            seq[i].pop(key, None)


def _after_cut(seq, times, lo, hi, indices, owners, rows, team, diameter, surface):
    # Re-enter only from this side of the cut. Two independent partial portrait
    # frames must be close to the same continuously observed teammate.
    if not seq[lo].get("break_before") or seq[lo].get("method") != "one_sided_visual_prior":
        return
    stop = bisect_right(times, times[lo] + 1600, lo, hi)
    end = next((i for i in range(lo, stop) if not _editable(seq[i])), stop)
    if end == stop or seq[end].get("method") != "occluded_portrait":
        return
    second = next((i for i in range(end + 1, stop) if seq[i].get("method") == "occluded_portrait"), None)
    if second is None or not 90 <= times[second] - times[end] <= 400:
        return
    if any(
        p.get("break_before") or (p.get("provenance") or {}).get("human_confirmed")
        for p in seq[lo + 1 : second + 1]
    ):
        return
    readings = indices[bisect_left(indices, lo) : bisect_right(indices, second)]
    if len(readings) < 4 or any(times[b] - times[a] > 300 for a, b in pairwise(readings)):
        return
    matches = []
    for i in readings:
        target = seq[end if i <= end else second]["position"]
        nearby = [
            (uid, side, xy, key) for uid, side, xy, key in owners[i] if math.dist(xy, target) <= diameter
        ]
        if len(nearby) != 1 or nearby[0][1] != team:
            return
        uid, _, xy, key = nearby[0]
        matches.append((uid, xy, key))
    if len({u for u, _, _ in matches}) != 1 or len({k for _, _, k in matches}) != len(matches):
        return
    # Check both partial readings against actual teammate measurements.
    for i in (end, second):
        j = min(range(len(readings)), key=lambda j: abs(times[readings[j]] - times[i]))
        if (
            abs(times[readings[j]] - times[i]) > 200
            or math.dist(matches[j][1], seq[i]["position"]) > 0.65 * diameter
        ):
            return
    knots = {i: (xy, [key]) for i, (_, xy, key) in zip(readings, matches) if i < end}
    votes = [
        i
        for i, (xy, _) in knots.items()
        if math.dist(seq[i]["position"], xy) > diameter
        and all(math.dist(pos, seq[i]["position"]) > 0.7 * diameter for pos, _, _ in rows[i])
    ]
    if len(votes) < 3 or any(
        math.dist(knots[a][0], knots[b][0]) > SPEED * (times[b] - times[a]) for a, b in pairwise(knots)
    ):
        return
    updates = _connect(seq, times, lo, end, knots, True, surface)
    if sum(i in votes and math.dist(xy, knots[i][0]) < 0.01 for i, xy, _ in updates) >= 3:
        _store(seq, times, updates, [end, second], diameter, matches[0][0])


def _reused_shared(seq, times, lo, hi):
    def signature(i):
        p = seq[i]
        if p.get("method") == "supported_shared_passage" and p.get("group_evidence_ids"):
            return tuple(p["group_evidence_ids"]), tuple(p["position"])

    for key, group in groupby(range(lo, hi), signature):
        if key:
            run = list(group)
            if times[run[-1]] - times[run[0]] >= 200:
                return True
    return False


def apply(routes, source, centers, surface=None):
    frames = routes["frames"]
    rect = (source.get("registration") or {}).get("rect")
    if not rect or not source.get("avatar_diameter_px") or not centers.get("frames"):
        return
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    times = [f["video_ms"] for f in frames]
    indices_by_time = {t: i for i, t in enumerate(times)}
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    colors = centers.get("team_colors") or {}
    rows = {}
    named_detections = {}
    for sample in centers["frames"]:
        i = indices_by_time.get(sample["video_ms"])
        if i is None:
            continue
        owners = {
            key: p["player_uid"]
            for p in frames[i]["players"]
            if named_root(p)
            for key in p["observation_ids"]
        }
        candidates = []
        named_detections[i] = []
        for d in sample["detections"]:
            uid = owners.get(d["id"])
            owner, color = teams.get(uid), colors.get(d.get("color"))
            if uid and (not color or color == owner):
                named_detections[i].append((uid, owner, d["position"], d["id"]))
            side = "conflict" if owner and color and owner != color else owner or color
            candidates.append((d["position"], d["id"], side))
        rows[i] = candidates
    indices = sorted(rows)
    allowed = [valid(f) for f in frames]
    for uid, team in teams.items():
        seq = [next(p for p in f["players"] if p["player_uid"] == uid) for f in frames]
        for lo, hi in _spans(frames, seq, times, allowed):
            for start in range(lo, hi):
                if seq[start].get("break_before"):
                    _after_cut(
                        seq, times, start, hi, indices, named_detections, rows, team, diameter, surface
                    )
            roots = [i for i in range(lo, hi) if named_root(seq[i])]
            if not roots:
                continue
            if (
                lo == 0
                and times[roots[0]] - times[0] <= 4500
                and seq[0].get("method") == "one_sided_visual_prior"
            ):
                end = next((i for i in range(roots[0] + 1) if not _editable(seq[i])), roots[0])
                if end and not any(
                    p.get("break_before") or (p.get("provenance") or {}).get("human_confirmed")
                    for p in seq[1 : roots[0] + 1]
                ):
                    _verify(
                        seq,
                        times,
                        indices,
                        rows,
                        0,
                        end,
                        [roots[0], roots[0]],
                        team,
                        diameter,
                        surface,
                        opening=True,
                    )
            for a, b in pairwise(roots):
                if times[b] - times[a] > 3500:
                    continue
                if any(p.get("break_before") for p in seq[a + 1 : b + 1]) or any(
                    (p.get("provenance") or {}).get("human_confirmed") for p in seq[a : b + 1]
                ):
                    continue
                for weak, group in groupby(range(a + 1, b), lambda i: _editable(seq[i])):
                    if weak:
                        run = list(group)
                        if _reused_shared(seq, times, run[0], run[-1] + 1):
                            _verify(
                                seq,
                                times,
                                indices,
                                rows,
                                run[0] - 1,
                                run[-1] + 1,
                                [a, b],
                                team,
                                diameter,
                                surface,
                                opening=False,
                            )
