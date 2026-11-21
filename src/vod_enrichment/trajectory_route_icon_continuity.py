"""Recheck short identity reversals and time stationary minimap icon disappearances."""

from bisect import bisect_left, bisect_right
import math

from . import trajectory_route_appearance as appearance
from . import trajectory_route_displacements as displacements
from .trajectory_route_visible_gaps import _spans
from .trajectory_routes import SPEED, _estimate


def _blend(a, b, w):
    return [x + w * (y - x) for x, y in zip(a, b)]


def _protected(state):
    return (
        state.get("break_before")
        or state.get("verified_displacement")
        or (state.get("provenance") or {}).get("human_confirmed")
    )


def _support(times, seq, indices):
    return [
        dict(
            video_ms=times[i],
            source=seq[i]["position_source"],
            observation_ids=list(seq[i].get("observation_ids") or []),
        )
        for i in indices
    ]


def _witness(states, start, end):
    life_ids = {s.get("life_segment_id") for s in states[start : end + 1]} - {None}
    return (
        appearance.named_root(states[start])
        and appearance.named_root(states[end])
        and len(life_ids) <= 1
        and not any(s.get("break_before") or s["life_state"] == "dead" for s in states[start : end + 1])
    )


def _replace(state, *args, **kwargs):
    _estimate(state, *args, **kwargs)
    for key in ("motion_model", "velocity_bridge_index"):
        state.pop(key, None)


def _peer_at_both_sides(peers, times, index, xy, diameter):
    witness = None
    for states, roots in peers:
        j = bisect_left(roots, index)
        k = bisect_right(roots, index)
        if j == 0 or k == len(roots):
            continue
        before, after = roots[j - 1], roots[k]
        if (
            max(times[index] - times[before], times[after] - times[index]) <= 425
            and _witness(states, before, after)
            and all(math.dist(states[i]["position"], xy) < 0.7 * diameter for i in (before, after))
        ):
            if witness is not None:
                return None
            witness = states, (before, after)
    return witness


def _retract_reversal(seq, times, indices, peers, diameter, surface):
    for left, i, right in zip(indices, indices[1:], indices[2:]):
        if not all(appearance.named_root(seq[j]) for j in (left, i, right)):
            continue
        a, point, b = (seq[j]["position"] for j in (left, i, right))
        if (
            times[right] - times[left] > 3200
            or math.dist(a, b) > 1.5 * diameter
            or min(math.dist(a, point), math.dist(b, point)) < 2 * diameter
            or seq[i].get("method") != "input_reconstruction"
        ):
            continue
        if any(
            _protected(s) or s.get("position_source") not in ("interpolated", "tracked", "observed")
            for s in seq[left : right + 1]
        ):
            continue
        witness = _peer_at_both_sides(peers, times, i, point, diameter)
        if not witness:
            continue
        peer, brackets = witness
        # Keep the outer tracking evidence that still agrees with its own anchor.
        lo, hi = left, right
        for start, stop, step, endpoint in ((left, i, 1, a), (right, i, -1, b)):
            edge = start
            for j in range(start + step, stop, step):
                if math.dist(seq[j]["position"], endpoint) > diameter:
                    break
                if seq[j]["position_source"] == "tracked":
                    edge = j
            if step == 1:
                lo = edge
            else:
                hi = edge
        pa, pb = seq[lo]["position"], seq[hi]["position"]
        dt = times[hi] - times[lo]
        if math.dist(pa, pb) > SPEED * dt:
            continue
        positions = [_blend(pa, pb, (times[j] - times[lo]) / dt) for j in range(lo + 1, hi)]
        if surface and any(surface.distance_at(p) > 1 for p in positions):
            continue
        rejected = dict(
            position=point,
            observation_ids=seq[i]["observation_ids"],
            competing_player_uid=peer[brackets[0]]["player_uid"],
            peer_support=_support(times, peer, brackets),
        )
        supports = _support(times, seq, sorted({left, lo, hi, right}))
        for j, pos in zip(range(lo + 1, hi), positions):
            _replace(seq[j], pos, "interpolated", "peer_identity_recheck", diameter, supports)
        seq[i]["retracted_binding"] = rejected


def _retime(seq, frames, times, source, diameter, peers, start, lo, hi, *, confirmed=None):
    # Limit native decoding to short bridges rushed between far, stationary endpoints.
    a, b = seq[lo]["position"], seq[hi]["position"]
    elapsed = times[hi] - times[lo]
    distance = math.dist(a, b)
    if (
        not 300 <= elapsed <= 2200
        or distance < max(2 * diameter, 0.80 * SPEED * elapsed)
        or any(_protected(s) for s in seq[lo : hi + 1])
    ):
        return
    flank = max(start, bisect_left(times, times[lo] - 450))
    if not any(
        s.get("position_source") in ("observed", "tracked")
        and s.get("position")
        and math.dist(s["position"], a) < 0.4 * diameter
        for s in seq[flank:lo]
    ):
        return
    named_left = lo
    if not appearance.named_root(seq[lo]):
        first = max(start, bisect_left(times, times[lo] - 1600))
        named_left = next((j for j in range(lo - 1, first - 1, -1) if appearance.named_root(seq[j])), None)
        if named_left is None or any(
            s.get("position") is None or _protected(s) or math.dist(s["position"], a) > 0.6 * diameter
            for s in seq[named_left : lo + 1]
        ):
            return
    result = displacements._native_change(source, frames, lo, hi, a, b)
    if not result:
        return
    _, evidence = result
    scores = evidence["native_switch_score_pairs"]
    # Anchor the departure to a sudden loss after a continuous, distinctive old icon.
    k = next((j for j, (old, _) in enumerate(scores) if old < 0.65), len(scores))
    if (
        k < 3
        or len(scores) - k < 2
        or scores[k - 1][0] - scores[k][0] < 0.22
        or max(s[0] for s in scores[k:]) > 0.55
    ):
        return
    split = lo + k
    simultaneous = min(s[1] for s in scores[k:]) >= 0.67 and max(s[1] for s in scores[:k]) < 0.55
    # An already occupied destination can hide the returning face. In that case
    # retain the destination as an ambiguous estimate only if walking there after
    # the departure is implausible and the group is independently observed.
    witness = None
    if not simultaneous:
        if distance <= SPEED * (times[hi] - times[split]) + 0.5 * diameter:
            return
        for peer, roots in peers:
            near = [
                j
                for j in roots[bisect_left(roots, split) : bisect_right(roots, hi)]
                if math.dist(peer[j]["position"], b) < diameter
            ]
            if (
                len(near) >= 2
                and max(times[near[0]] - times[split], times[hi] - times[near[-1]]) <= 650
                and times[near[-1]] - times[near[0]] >= 200
                and _witness(peer, near[0], near[-1])
            ):
                witness = _support(times, peer, (near[0], near[-1]))
                for item in witness:
                    item["player_uid"] = peer[near[0]]["player_uid"]
                break
        if not witness:
            return
    support = _support(times, seq, sorted({named_left, lo, hi, confirmed if confirmed is not None else hi}))
    for j in range(lo + 1, hi):
        old = j < split
        ambiguous = not old and not simultaneous
        method = "occluded_relocation_prior" if ambiguous else "stationary_icon_timing"
        _replace(
            seq[j],
            a if old else b,
            "prior_only" if ambiguous else "tracked",
            method,
            distance if ambiguous else diameter,
            support + (witness or []),
            assigned=not ambiguous and (not old or seq[lo].get("identity_status") == "assigned"),
        )
    seq[split]["break_before"] = True
    seq[split]["icon_departure"] = dict(
        video_ms=times[split],
        old_score=scores[k - 1][0],
        next_old_score=scores[k][0],
        destination_obscured=not simultaneous,
    )


def apply(routes, source, surface=None):
    frames = routes["frames"]
    rect = (source.get("registration") or {}).get("rect")
    if not frames or not rect or not source.get("avatar_diameter_px"):
        return
    diameter = 100 * source["avatar_diameter_px"] / max(rect[2:])
    times = [f["video_ms"] for f in frames]
    allowed = [appearance.valid(f) for f in frames]
    seqs = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            seqs[p["player_uid"]].append(p)
    roots = {
        u: [i for i, s in enumerate(seq) if allowed[i] and appearance.named_root(s)]
        for u, seq in seqs.items()
    }
    for p in routes["roster"]:
        uid = p["player_uid"]
        seq = seqs[uid]
        teammates = [
            q["player_uid"]
            for q in routes["roster"]
            if q["player_uid"] != uid and q["team_uid"] == p["team_uid"]
        ]
        for lo, hi in _spans(frames, seq, times, allowed):
            nodes = roots[uid][bisect_left(roots[uid], lo) : bisect_left(roots[uid], hi)]
            if not nodes:
                continue
            peers = [
                (seqs[v], roots[v][bisect_left(roots[v], lo) : bisect_left(roots[v], hi)]) for v in teammates
            ]
            _retract_reversal(seq, times, nodes, peers, diameter, surface)
            if p.get("agent") not in ("omen", "phoenix", "chamber", "yoru") or not source.get("media_path"):
                continue
            left = lo
            while left + 1 < hi:
                if seq[left + 1].get("method") != "bracketed_motion":
                    left += 1
                    continue
                right = left + 2
                while right < hi and seq[right].get("method") == "bracketed_motion":
                    right += 1
                if right < hi and seq[left].get("position_source") in ("observed", "tracked"):
                    confirmed = right
                    if (
                        seq[right].get("method") == "reacquired_portrait"
                        and seq[right].get("position_source") == "tracked"
                        and seq[right].get("identity_status") == "assigned"
                        and not _protected(seq[right])
                    ):
                        # A gallery match can precede the named detector sample by one frame.
                        confirmed += 1
                    if (
                        confirmed < hi
                        and appearance.named_root(seq[confirmed])
                        and times[confirmed] - times[right] <= 225
                        and (confirmed == right or not _protected(seq[confirmed]))
                        and seq[right].get("position") is not None
                        and math.dist(seq[right]["position"], seq[confirmed]["position"]) < 0.4 * diameter
                    ):
                        _retime(
                            seq, frames, times, source, diameter, peers, lo, left, right, confirmed=confirmed
                        )
                left = right
