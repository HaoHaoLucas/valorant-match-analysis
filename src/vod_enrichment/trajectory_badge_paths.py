"""Observer proposal for weak isolated roots outside registered map art.

No player lookup by name, no event geometry or reference files.  Only existing
coordinates of living players change.  The badge selects a nearby *native*
teammate path, never the point itself. A teammate always owns its observations.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby, pairwise
from math import dist
from statistics import median
from .trajectory_opening_paths import _sample
from .trajectory_prior_paths import _native, _strong, _reachable
from .trajectory_static_marks import _visible
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import (
    anchored_measurements,
    carrier_conflict,
    nodes,
    observer_timeline,
    valid_point,
)
from .trajectory_v2 import SPEED


def _mark(p, t, obs, surface):
    if p.get("position_source") not in ("observed", "tracked"):
        return False
    if not valid_point(p.get("position")) or surface.distance_at(p["position"]) < 1.5:
        return False
    d = _native(p, t, obs)
    return bool(
        d
        and d.get("detector_score", 1) < 0.8
        and not (
            d.get("detector_score", 0) >= 0.75
            and d.get("visual_identity_scores", {}).get(p["player_uid"], 0) >= 0.9
        )
        and not d.get("native_portrait_evidence")
        and "pov_uids" not in d
        and p["player_uid"] not in d.get("suppressed_uids", ())
        and not any(
            d.get(k)
            for k in (
                "shared_uids",
                "named_pov_evidence",
                "native_arc_evidence",
                "casualty_evidence",
            )
        )
    )


def _spans(states, times, obs, surface):
    roots = [
        i
        for i, p in enumerate(states)
        if p.get("observation_ids") and p.get("position")
    ]

    # Define each episode before testing its reliability. A protected first
    # observation must veto the entire episode, not expose a weaker suffix.
    def outside(i):
        return (
            valid_point(states[i]["position"])
            and surface.distance_at(states[i]["position"]) >= 1.5
        )

    for eligible, rows in groupby(roots, outside):
        if not eligible:
            continue
        ids = list(rows)
        if not all(_mark(states[i], times[i], obs, surface) for i in ids):
            continue
        if len(ids) > 6 or times[ids[-1]] - times[ids[0]] > 450:
            continue
        rejected = {states[i]["observation_ids"][0] for i in ids}
        if len(rejected) != len(ids):
            continue

        def dependent(i):
            p = states[i]
            support = p.get("support_ids")
            return bool(
                p.get("position")
                and not p.get("observation_ids")
                and p.get("method") in ("v2_last_or_next_location", "v2_bracket")
                and support
                and set(support) <= rejected
            )

        lo, hi = ids[0], ids[-1]
        while lo and dependent(lo - 1):
            lo -= 1
        while hi + 1 < len(states) and dependent(hi + 1):
            hi += 1
        if any(i not in ids and not dependent(i) for i in range(lo, hi + 1)):
            continue
        if any(
            0 <= j < len(states)
            and states[j].get("position")
            and (
                set(states[j].get("support_ids", ())) & rejected
                or dist(states[j]["position"], states[i]["position"]) <= 5
            )
            for i, j in ((ids[0], lo - 1), (ids[-1], hi + 1))
        ):
            continue
        a = next(
            (i for i in range(lo, hi + 1) if states[i]["life_state"] == "alive"), None
        )
        if a is None or times[hi] - times[a] > 3800:
            continue
        if any(states[i]["life_state"] != "unknown" for i in range(lo, a)):
            continue
        if a > lo and (lo != 0 or times[a] - times[0] > 2500):
            continue
        yield lo, a, hi, ids, rejected


def _safe(raw, timeline, states, uid, lo, a, stop):
    frames, times, index, teams, obs, ticks, barriers = timeline
    if any(u == uid and times[lo] <= t <= times[stop] for u, t in barriers):
        return False
    if any(
        not _visible(obs[t])
        or obs[t].get("pov_nameplate", {}).get("player_uid") == uid
        or any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for d in obs[t]["detections"]
        )
        for t in ticks[bisect_left(ticks, times[lo]) : bisect_right(ticks, times[stop])]
    ):
        return False
    life = states[a].get("life_segment_id")
    for i in range(lo, stop + 1):
        p = states[i]
        if (
            not _visible(frames[i])
            or not _visible(raw["frames"][i])
            or p.get("provenance", {}).get("human_confirmed")
            or (i > lo and times[i] - times[i - 1] > 250)
            or p.get("life_state") != ("unknown" if i < a else "alive")
            or (i >= a and p.get("life_segment_id") != life)
            or p.get("boundary_reason") not in (None, "unsupported_prior_reacquisition")
            or any(
                p.get(k)
                for k in (
                    "verified_life_return",
                    "verified_displacement",
                    "camera_gap_estimate",
                    "native_neighbor_ids",
                    "position_region",
                    "identity_conflict",
                )
            )
        ):
            return False
    return True


def verified_badges(raw, timeline, uid, a, b):
    """Check a single carrier and distinct HUD/minimap evidence on the native grid."""
    frames, times, index, teams, obs, ticks, barriers = timeline
    ids = set()
    rows = []
    for k, v in raw.get("spike_carrier_samples", {}).items():
        t = float(k)
        if not v or not times[a] <= t <= times[b]:
            continue
        if (
            t not in index
            or v.get("method") != "named_hud_and_minimap_spike"
            or v.get("video_ms") != t
            or v.get("player_uid") not in teams
            or teams[v["player_uid"]] != teams[uid]
            or v.get("hud_badge_score", 0) < 0.63
            or not v.get("evidence_ids")
            or len(set(v["evidence_ids"])) < 2
            or ids.intersection(v["evidence_ids"])
            or not 0 < v.get("radius_percent", 0) <= 8
            or not valid_point(v.get("center"))
        ):
            return []
        ids.update(v["evidence_ids"])
        rows.append((t, v))
    rows.sort(key=lambda row: row[0])
    if (
        len(rows) < 6
        or len({v["player_uid"] for t, v in rows}) != 1
        or rows[-1][0] - rows[0][0] < 650
        or rows[0][0] - times[a] > 250
        or times[b] - rows[-1][0] > 250
        or any(
            y <= x
            or y - x > 425
            or dist(v["center"], w["center"]) > 2 + (y - x) * SPEED
            for (x, v), (y, w) in pairwise(rows)
        )
    ):
        return []
    return rows


def _track(timeline, states, surface, uid, a, b, badges, report):
    frames, times, index, teams, obs, ticks, barriers = timeline
    carrier = badges[0][1]["player_uid"]
    same = carrier == uid
    peers = {
        p["player_uid"]: s
        for s, p in enumerate(frames[0]["players"])
        if p["player_uid"] != uid and teams[p["player_uid"]] == teams[uid]
    }
    continuous = {
        u: s
        for u, s in peers.items()
        if not any(
            p.get("life_state") != "alive"
            or i > a
            and (p.get("break_before") or p.get("boundary_reason"))
            or p.get("life_segment_id")
            != frames[a]["players"][s].get("life_segment_id")
            or any(
                p.get(k)
                for k in (
                    "identity_conflict",
                    "verified_displacement",
                    "verified_life_return",
                )
            )
            for i in range(a, b + 1)
            for p in (frames[i]["players"][s],)
        )
    }
    if not same and (len(continuous) != 4 or carrier not in continuous):
        return []
    if any(u in continuous and times[a] <= t <= times[b] for u, t in barriers):
        return []
    required = ticks[bisect_left(ticks, times[a]) : bisect_right(ticks, times[b])]
    by_peer = defaultdict(list)
    groups = []
    for t in required:
        frame = frames[index[t]]
        marker = min(badges, key=lambda z: abs(z[0] - t))[1]
        eligible = {
            did: owner
            for xy, did, owner, _ in nodes(obs[t], frame, teams[uid], teams, uid)
            if owner in continuous
        }
        positions = []
        nearby = []
        assigned = 0
        for u, s in continuous.items():
            p = frame["players"][s]
            if valid_point(p.get("position")) and p.get("position_source") in (
                "observed",
                "tracked",
                "interpolated",
                "group_shared",
            ):
                positions.append(p["position"])
            if p.get("position_source") != "observed" or (
                same and p.get("identity_status") != "assigned"
            ):
                continue
            d = _native(p, t, obs)
            if (
                not d
                or not anchored_measurements(timeline, index[t], p)
                or d.get("detector_score", 0) < 0.65
                or d.get("visual_team_uid") != teams[uid]
                or eligible.get(d["detection_id"]) != u
                or surface.distance_at(p["position"]) > 0.75
            ):
                continue
            xy = p["position"]
            delta = dist(xy, marker["center"])
            if u == carrier and delta > marker["radius_percent"] + 0.5 + SPEED * abs(
                t - marker["video_ms"]
            ):
                return []
            if delta <= marker["radius_percent"] + 0.5:
                by_peer[u].append((t, xy, p["observation_ids"], delta))
            nearby.append((xy, d["detection_id"]))
            assigned += int(p.get("identity_status") == "assigned")
        if same:
            continue
        # The HUD may identify the carrier while its portrait is obscured.
        # Require local video evidence for the group and reject a conflicting
        # observed carrier instead of hiding it behind a team median.
        carrier_state = frame["players"][continuous[carrier]]
        if carrier_state.get("position_source") in ("observed", "tracked") and (
            not anchored_measurements(timeline, index[t], carrier_state)
            or dist(carrier_state["position"], marker["center"])
            > marker["radius_percent"] + 0.5 + SPEED * abs(t - marker["video_ms"])
        ):
            return []
        if len(positions) != 4 or len(nearby) < 2 or not assigned:
            continue
        median_xy = [median(xy[j] for xy, _ in nearby) for j in (0, 1)]
        if (
            max(dist(xy, median_xy) for xy in positions) > 6
            or dist(median_xy, marker["center"]) > 5
        ):
            continue
        groups.append(
            (
                t,
                median_xy,
                [did for _, did in nearby],
                dist(median_xy, marker["center"]) / marker["radius_percent"],
            )
        )
    if same:
        ranked = sorted(
            [(len(v), -median(p[3] for p in v), u) for u, v in by_peer.items()],
            reverse=True,
        )
        if not ranked:
            return []
        # A roster ID is not a visual tie breaker, even when two peers pass
        # near the same badge for the entire duration.
        if (
            len(ranked) > 1
            and ranked[0][0] - ranked[1][0] <= 0.1 * len(required)
            and ranked[0][1] - ranked[1][1] <= 0.5
        ):
            return []
        peer = ranked[0][2]
        path = by_peer[peer]
        report["peer"] = peer
        if median(p[3] for p in path) > 3.75:
            return []
    else:
        if not groups or sum(row[3] <= 1 for row in groups) < 0.8 * len(groups):
            return []
        path = groups
    report["direct"] = {p: len(x) for p, x in by_peer.items()}
    report["ticks"] = len(required)
    report["hits"] = len(path)
    if (
        len(path) < 0.75 * len(required)
        or len(path) < 6
        or path[0][0] - times[a] > 225
        or times[b] - path[-1][0] > 225
        or any(y[0] - x[0] > 250 for x, y in pairwise(path))
    ):
        return []
    if any(dist(xy, states[index[t]]["position"]) < 12 for t, xy, _, _ in path):
        return []
    if dist(path[-1][1], states[b + 1]["position"]) > 5:
        return []
    return path


def _updates(timeline, states, surface, uid, a, b, path, badges, window):
    frames, times, index, teams, obs, ticks, barriers = timeline
    knots = []
    for t, xy, ids, _ in path:
        close = [n for n in path if abs(n[0] - t) <= 180]
        pt = [sum(v[1][axis] for v in close) / len(close) for axis in (0, 1)]
        knots.append(
            (t, pt, list(dict.fromkeys(oid for row in close for oid in row[2])))
        )
    if knots[0][0] > times[a]:
        knots.insert(0, (times[a], *knots[0][1:]))
    if knots[-1][0] < times[b]:
        knots.append((times[b], *knots[-1][1:]))
    stamp = [v[0] for v in knots]
    changes = []
    for i in range(a, b + 1):
        t = times[i]
        old = states[i]
        xy, ids = _sample(knots, stamp, t)
        rate = max(0.0, 1 - (times[b + 1] - t) / 500)
        end = states[b + 1]
        xy = [v + rate * (w - v) for v, w in zip(xy, end["position"])]
        if rate > 0:
            ids = list(dict.fromkeys(ids + end["observation_ids"]))
        if (
            not valid_point(xy)
            or surface.distance_at(xy) > 0.75
            or dist(xy, old["position"]) < 12
        ):
            return []
        state = dict(old)
        retire_measurements(old, state)
        state.update(
            position=xy,
            method="offmap_badge_path",
            identity_candidates=[uid],
            position_source="extrapolated",
            support_ids=ids,
            uncertainty={"radius_percent": 6.0},
            break_before=(i == a or bool(old.get("break_before"))),
        )
        changes.append(
            dict(player_uid=uid, video_ms=t, window_id=window, replacement=state)
        )
    positions = [row["replacement"]["position"] for row in changes] + [
        states[b + 1]["position"]
    ]
    if any(
        dist(x, y) > (times[i + 1] - times[i]) * SPEED + 1e-6
        for i, (x, y) in enumerate(pairwise(positions), a)
    ):
        return []
    for t, v in badges:
        if dist(positions[index[t] - a], v["center"]) > v["radius_percent"] + 0.5:
            return []
    return changes


def propose_badge_paths(raw, routes, *, surface, _timeline=None):
    out = dict(windows=[], proposals=[])
    if surface is None or any(
        r.get("minimap_team_uid") is not None for r in (raw, routes)
    ):
        return out
    timeline = _timeline or observer_timeline(raw, routes)
    frames, times, index, teams, obs, ticks, barriers = timeline
    for slot, member in enumerate(frames[0]["players"]):
        uid = member["player_uid"]
        states = [f["players"][slot] for f in frames]
        for lo, a, b, roots, rejected in _spans(states, times, obs, surface):
            row = dict(
                player_uid=uid,
                start_ms=times[a],
                end_ms=times[b],
                root_ids=sorted(rejected),
                distances=[
                    float(surface.distance_at(states[i]["position"])) for i in roots
                ],
                status="missing_flank",
            )
            window = len(out["windows"])
            out["windows"].append(row)
            if (
                b + 1 >= len(times)
                or not anchored_measurements(timeline, b + 1, states[b + 1])
                or surface.distance_at(states[b + 1]["position"]) > 0.75
            ):
                continue
            if times[b + 1] - times[b] > 125 or states[b + 1].get(
                "boundary_reason"
            ) not in (None, "unsupported_prior_reacquisition"):
                continue
            strong = [
                i
                for i in range(b + 1, min(len(times), b + 70))
                if times[i] - times[b] <= 1000
                and _strong(states[i], times[i], obs, surface)
                and anchored_measurements(timeline, i, states[i])
                and states[i].get("identity_status") == "assigned"
                and dist(states[i]["position"], states[b + 1]["position"]) < 5
                and _reachable(states, times, b + 1, i)
            ]
            if not strong:
                continue
            row.update(strong_ms=times[strong[0]], status="boundary")
            if not _safe(raw, timeline, states, uid, lo, a, strong[0]):
                continue
            if any(
                states[i].get("position")
                and dist(states[i]["position"], states[b + 1]["position"]) < 12
                for i in roots
            ):
                continue
            if any(
                p.get("player_uid") != uid
                and rejected.intersection(p.get("observation_ids", ()))
                for i in roots
                for p in frames[i]["players"]
            ):
                continue
            row["status"] = "insufficient_badges"
            badges = verified_badges(raw, timeline, uid, a, b)
            if not badges:
                continue
            owner = badges[0][1]["player_uid"]
            if owner != uid and (
                min(row["distances"]) <= 3
                or len(strong) < 2
                or not _safe(raw, timeline, states, uid, lo, a, strong[1])
            ):
                continue
            row.update(
                carrier=owner,
                kind="carrier" if owner == uid else "full_squad",
                count=len(badges),
                badge_ids=[v["evidence_ids"] for t, v in badges],
                status="insufficient_native_support",
            )
            path = _track(timeline, states, surface, uid, a, b, badges, row)
            if not path:
                continue
            row["status"] = "unsafe_route"
            changes = _updates(
                timeline, states, surface, uid, a, b, path, badges, window
            )
            if not changes or carrier_conflict(raw, uid, changes):
                continue
            row.update(status="proposed", changed=len(changes))
            out["proposals"].extend(changes)
    out.update(
        considered=len(out["windows"]),
        proposed=sum(w["status"] == "proposed" for w in out["windows"]),
    )
    return out
