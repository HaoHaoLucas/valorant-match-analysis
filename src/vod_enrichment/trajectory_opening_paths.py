"""Reconsider a weak first location when a visible group leads to a named anchor."""

from bisect import bisect_right
from collections import Counter
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_static_marks import _visible
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import (
    carrier_conflict,
    nodes,
    observer_timeline,
    valid_point,
)
from .trajectory_v2 import SPEED, _unknown_position


def _prefix(states, times, surface):
    observed = [
        i
        for i, p in enumerate(states)
        if times[i] - times[0] <= 11000
        and p.get("position")
        and p.get("observation_ids")
    ]
    if len(observed) < 3:
        return None
    origin = states[observed[0]]["position"]
    n = next(
        (
            j
            for j, i in enumerate(observed)
            if dist(states[i]["position"], origin) > 0.7
        ),
        None,
    )
    if not n or n > 6:
        return None
    first = observed[:n]
    b = observed[n]
    anchor = states[b]
    if (
        times[b] - times[0] > 10000
        or times[first[-1]] - times[first[0]] > 400
        or anchor.get("method") != "v2_track_assignment"
        or anchor.get("identity_status") != "assigned"
        or dist(anchor["position"], origin) < 20
        or surface.distance_at(anchor["position"]) > 0.75
    ):
        return None
    a = next(
        (i for i in range(first[0] + 1) if states[i]["life_state"] == "alive"), None
    )
    if a is None or times[b] - times[a] < 1500:
        return None
    far = surface.distance_at(origin) > 10
    if far and (
        n != 1 or times[b] - times[a] > 3500 or times[b] - times[first[0]] < 1000
    ):
        return None
    if not far and n < 2:
        return None
    after = [
        i
        for i in observed[n:]
        if times[i] - times[b] <= 500
        and states[i].get("method") == "v2_track_assignment"
        and states[i].get("position_source") == "observed"
        and states[i].get("identity_status") == "assigned"
        and dist(states[i]["position"], anchor["position"])
        <= 1 + (times[i] - times[b]) * SPEED
    ]
    required = 3 if far else 2
    if len(after) >= required:
        return first, a, b, after[required - 1], far
    return None


def _weak(states, first, times, obs, team, far):
    same = 0
    for i in first:
        p = states[i]
        if (
            p.get("method") != "v2_track_assignment"
            or p.get("position_source") != "tracked"
            or len(p["observation_ids"]) != 1
            or (not far and p.get("identity_status") != "ambiguous")
        ):
            return False
        matches = [
            d
            for d in obs.get(times[i], {}).get("detections", ())
            if d["detection_id"] == p["observation_ids"][0]
        ]
        if len(matches) != 1:
            return False
        d = matches[0]
        if (
            d.get("shared_uids")
            or d.get("named_pov_evidence")
            or d.get("native_arc_evidence")
            or "pov_uids" in d
            or dist(d["center_plot"], p["position"]) > 0.25
            or max(d.get("visual_identity_scores", {}).values(), default=1)
            >= (0.8 if far else 0.5)
            or (far and d.get("detector_score", 1) >= 0.75)
        ):
            return False
        same += d.get("visual_team_uid") == team
    return far or same <= 0.25 * len(first)


def _continuous(raw, frames, times, states, first, a, b, last, far):
    for i in range(last + 1):
        p = states[i]
        if (
            not _visible(frames[i])
            or not _visible(raw["frames"][i])
            or p["life_state"] != ("alive" if i >= a else "unknown")
            or (i >= a and p.get("life_segment_id") != states[a].get("life_segment_id"))
            or (i > 0 and times[i] - times[i - 1] > 250)
            or any(
                p.get(k)
                for k in (
                    "identity_conflict",
                    "position_region",
                    "camera_gap_estimate",
                    "verified_life_return",
                    "verified_displacement",
                    "native_neighbor_ids",
                )
            )
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or (not far and p.get("break_before"))
        ):
            return False
        if i >= b or i in first:
            continue
        if far:
            if not (
                p["method"] == "unsupported_identity_prior"
                or (
                    p["method"] == "v2_last_or_next_location"
                    and p.get("support_ids") == states[first[0]]["observation_ids"]
                )
            ):
                return False
        elif p["method"] not in ("v2_last_or_next_location", "v2_bracket"):
            return False
    return True


def _trace(ticks, stop, anchor, teams, uid, surface, frames, index):
    """Trace back through native centers. A crowd median is never a portrait observation."""
    chain = [(stop, anchor["position"], anchor["observation_ids"], 1)]
    for tick in reversed(ticks):
        t = tick["video_ms"]
        previous, center, _, _ = chain[-1]
        eligible = {
            did: owner
            for _, did, owner, _ in nodes(
                tick, frames[index[t]], teams[uid], teams, uid
            )
        }
        pool = [
            d
            for d in tick["detections"]
            if d["detection_id"] in eligible
            and d.get("visual_team_uid") == teams[uid]
            and d.get("detector_score", 0) >= 0.5
            and surface.distance_at(d["center_plot"]) <= 0.75
            and dist(d["center_plot"], center) <= 6
        ]
        if not pool:
            continue
        xy = [median(d["center_plot"][axis] for d in pool) for axis in (0, 1)]
        named = [
            d
            for d in pool
            if eligible[d["detection_id"]] is None
            and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.8
            and d["detector_score"] >= 0.75
        ]
        if len(named) == 1:
            xy = named[0]["center_plot"]
        if dist(xy, center) <= 1.5 + (previous - t) * SPEED:
            chain.append((t, xy, [d["detection_id"] for d in pool], len(pool)))
    path = [chain[0]]
    for t, _, _, n in chain[1:]:
        neighbors = [p for p in chain if abs(p[0] - t) <= 125]
        center = [median(p[1][axis] for p in neighbors) for axis in (0, 1)]
        if dist(path[-1][1], center) <= (path[-1][0] - t) * SPEED:
            path.append((t, center, [oid for p in neighbors for oid in p[2]], n))
    return list(reversed(path))


def _sample(path, times, t):
    i = min(len(path) - 1, max(1, bisect_right(times, t)))
    left, right = path[i - 1], path[i]
    f = (t - left[0]) / (right[0] - left[0])
    xy = [x + f * (y - x) for x, y in zip(left[1], right[1])]
    return xy, list(dict.fromkeys(left[2] + right[2]))


def _corroborated(raw, frames, index, path, pts, teams, uid, far, report):
    direct, shared = Counter(), Counter()
    for t, xy, ids, _ in path:
        for peer in frames[index[t]]["players"]:
            who = peer["player_uid"]
            if (
                who == uid
                or teams[who] != teams[uid]
                or peer.get("identity_conflict")
                or peer.get("life_state") != "alive"
                or not peer.get("position")
                or dist(xy, peer["position"]) > 4.5
                or not set(ids).intersection(
                    peer.get("observation_ids") or peer.get("support_ids", ())
                )
            ):
                continue
            if peer["position_source"] == "observed":
                direct[who] += 1
            if peer["method"] == "v2_visible_team_group":
                shared[who] += 1
    report.update(direct=dict(direct), shared=dict(shared))
    if far:
        return any(
            d != s and direct[d] >= 0.9 * len(path) and shared[s] >= 0.9 * len(path)
            for d in direct
            for s in shared
        )
    if not direct or max(direct.values()) < 0.75 * len(path):
        return False
    badges, evidence = [], set()
    for stamp, v in raw.get("spike_carrier_samples", {}).items():
        t = float(stamp)
        if not v or not pts[0] <= t < pts[-1]:
            continue
        if (
            v.get("player_uid") == uid
            or teams.get(v.get("player_uid")) != teams[uid]
            or v.get("method") != "named_hud_and_minimap_spike"
            or v.get("video_ms") != t
            or t not in index
            or v.get("hud_badge_score", 0) < 0.63
            or not v.get("evidence_ids")
            or evidence.intersection(v["evidence_ids"])
            or not valid_point(v.get("center"))
            or not 0 < v.get("radius_percent", 0) <= 8
            or dist(_sample(path, pts, t)[0], v["center"]) > 5
        ):
            return False
        evidence.update(v["evidence_ids"])
        carrier = next(
            p for p in frames[index[t]]["players"] if p["player_uid"] == v["player_uid"]
        )
        if (
            carrier.get("position_source") in ("observed", "tracked")
            and carrier.get("position") is not None
            and dist(carrier["position"], v["center"]) > v["radius_percent"]
        ):
            return False
        badges.append(v)
    report["carrier_readings"] = len(badges)
    stamps = {v["video_ms"] for v in badges}
    if (
        len(stamps) < 8
        or len({v["player_uid"] for v in badges}) != 1
        or max(stamps) - min(stamps) < 750
    ):
        return False
    slot = next(
        i
        for i, p in enumerate(frames[0]["players"])
        if p["player_uid"] == badges[0]["player_uid"]
    )
    start, stop = index[min(stamps)], index[max(stamps)]
    life = frames[start]["players"][slot].get("life_segment_id")
    return all(
        peer.get("life_state") == "alive"
        and peer.get("life_segment_id") == life
        and not peer.get("identity_conflict")
        and not peer.get("verified_displacement")
        and not peer.get("verified_life_return")
        for frame in frames[start : stop + 1]
        for peer in (frame["players"][slot],)
    )


def propose_openings(raw, routes, *, surface, _timeline=None):
    result = dict(windows=[], proposals=[])
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return result
    frames, times, index, teams, obs, ticks, barriers = _timeline or observer_timeline(
        raw, routes
    )
    plans = []
    for slot, member in enumerate(frames[0]["players"]):
        uid = member["player_uid"]
        states = [frame["players"][slot] for frame in frames]
        candidate = _prefix(states, times, surface)
        if candidate is None:
            continue
        first, a, b, last, far = candidate
        if not _weak(states, first, times, obs, teams[uid], far):
            continue
        report = dict(
            player_uid=uid,
            start_ms=times[a],
            end_ms=times[b],
            off_map=bool(far),
            status="boundary",
        )
        result["windows"].append(report)
        pre = [obs[t] for t in ticks if t <= times[last]]
        if (
            not _continuous(raw, frames, times, states, first, a, b, last, far)
            or any(u == uid and t <= times[last] for u, t in barriers)
            or any(
                not _visible(o)
                or (
                    o["video_ms"] < times[b]
                    and o.get("pov_nameplate", {}).get("player_uid") == uid
                    and any(
                        d.get("named_pov_evidence", {}).get("player_uid") == uid
                        for d in o["detections"]
                    )
                )
                for o in pre
            )
        ):
            continue
        rows = [o for o in pre if times[a] <= o["video_ms"] < times[b]]
        path = _trace(rows, times[b], states[b], teams, uid, surface, frames, index)
        pts = [p[0] for p in path]
        report.update(
            status="insufficient_support", ticks=len(rows), hits=len(path) - 1
        )
        if (
            not rows
            or len(path) - 1 < 0.8 * len(rows)
            or pts[0] != times[a]
            or any(t - s > 250 for s, t in pairwise(pts))
            or sum(n >= 2 for _, _, _, n in path) < (0.45 if far else 0.65) * len(path)
            or not _corroborated(raw, frames, index, path, pts, teams, uid, far, report)
        ):
            continue
        changes = []
        for i in range(a, b):
            old = states[i]
            if old.get("position") is None:
                continue
            xy, ids = _sample(path, pts, times[i])
            if (
                surface.distance_at(xy) > 0.75
                or dist(xy, states[first[0]]["position"]) < 15
            ):
                break
            state = dict(old)
            retire_measurements(old, state)
            state.update(
                position=xy,
                position_source="extrapolated",
                method="opening_crowd_estimate",
                support_ids=ids,
                identity_candidates=[uid],
                break_before=(
                    not changes
                    or states[i - 1].get("position") is None
                    or bool(old.get("break_before"))
                ),
                uncertainty={"radius_percent": 6.0},
            )
            changes.append(
                dict(
                    video_ms=times[i],
                    player_uid=uid,
                    window_id=len(result["windows"]) - 1,
                    replacement=state,
                )
            )
        else:
            if changes:
                # Earlier unknown-life priors can point back to the very same
                # observation. Withhold only these dependent guesses. Never
                # extend the crowd path into a time with unknown life state.
                rejected = {oid for i in first for oid in states[i]["observation_ids"]}
                for i, old in enumerate(states[:a]):
                    if (
                        old.get("method") != "v2_last_or_next_location"
                        or old.get("position_source") != "prior_only"
                        or not rejected.intersection(old.get("support_ids", ()))
                    ):
                        continue
                    state = dict(old)
                    state.update(
                        _unknown_position(),
                        method="unsupported_identity_prior",
                        break_before=True,
                    )
                    for k in ("support_ids", "uncertainty", "conditional_alive"):
                        state.pop(k, None)
                    changes.append(
                        dict(
                            video_ms=times[i],
                            player_uid=uid,
                            window_id=len(result["windows"]) - 1,
                            replacement=state,
                        )
                    )
                if carrier_conflict(raw, uid, changes):
                    report["status"] = "carrier_conflict"
                    continue
                plans.append((report, changes))
    if len(plans) == 1:
        plans[0][0]["status"] = "proposed"
        result["proposals"] = plans[0][1]
    else:
        for report, _ in plans:
            report["status"] = "competing_window"
    result.update(
        considered=len(result["windows"]), proposed=int(bool(result["proposals"]))
    )
    return result
