"""A conservative verifier for an already solved team path, not a new path fitter.

Call after _support has populated displacement stats. The caller must keep
the same boundary / map surface / path_is_unique / carrier_conflict checks.
"""

from bisect import bisect_left
from math import dist
from statistics import median

from .trajectory_team_paths import anchored_measurements, valid_point


def carrier_overlap_support(
    raw, timeline, states, a, b, path, layers, diameter, report
):
    frames, times, index, teams, obs, _, _ = timeline
    uid = states[a]["player_uid"]
    team = teams[uid]
    if (
        not 0 < diameter <= 8
        or len(path) < 0.90 * len(layers)
        or len(path) < 5
        or report.get("far_fraction", 0) < 0.20
        or report.get("max_delta", 0) < 10
        or any(
            states[i].get("method") != "v2_track_assignment"
            or not anchored_measurements(timeline, i, states[i], diameter=diameter)
            for i in (a, b)
        )
    ):
        return False
    start, end = times[a], times[b]
    if path[0][0] != start or path[-1][0] != end:
        return False
    ticks = []
    free = set()
    remaining = set()
    quality = []
    opts = dict(layers)
    by_time = {}
    ids = set()
    last_free = start
    for t, point, did, owner, _ in path[1:-1]:
        i = index[t]
        players = frames[i]["players"]
        dets = {d["detection_id"]: d for d in obs[t]["detections"]}
        d = dets.get(did)
        if (
            not d
            or did in ids
            or d.get("visual_team_uid") != team
            or d.get("shared_uids")
            or d.get("casualty_evidence")
            or d.get("detector_score", 0) < 0.25
            or t - last_free > 1000
        ):
            return False
        ids.add(did)
        quality.append(d["detector_score"])
        ticks.append(t)
        by_time[t] = (point, did, dets)
        owners = {oid: p for p in players for oid in p.get("observation_ids", ())}
        if owner is not None or did in owners:
            # Spatial context only: never consume or relabel a teammate's measurement.
            p = owners.get(did)
            if (
                not p
                or owner != p["player_uid"]
                or owner == uid
                or teams[owner] != team
                or p.get("position_source") not in ("tracked", "observed")
                or not anchored_measurements(timeline, i, p, diameter=diameter)
            ):
                return False
            continue
        last_free = t
        free.add(t)
        others = [
            p
            for p in players
            if teams[p["player_uid"]] == team and p["player_uid"] != uid
        ]
        if any(p.get("life_state") not in ("alive", "dead") for p in others):
            continue
        alive = [p for p in others if p["life_state"] == "alive"]
        if (
            len(alive) >= 2
            and all(
                p.get("position_source") in ("observed", "tracked")
                and anchored_measurements(timeline, i, p, diameter=diameter)
                for p in alive
            )
            and [
                oid
                for _, oid, _, _ in opts[t]
                if oid not in owners and dets[oid].get("detector_score", 0) >= 0.5
            ]
            == [did]
        ):
            remaining.add(t)
    if (
        end - last_free > 1000
        or len(free) < 0.85 * len(ticks)
        or median(quality) < 0.75
    ):
        return False

    samples = sorted(
        (
            (float(k), v)
            for k, v in raw.get("spike_carrier_samples", {}).items()
            if v and start < float(k) < end
        ),
        key=lambda row: row[0],
    )
    seen = set()
    evidence = set()
    hits = {}
    independent = set()
    far = set()
    slot = set()
    trailing = []
    last_target = None
    # 59.94 Hz native PTS gives 100.10 ms HUD intervals. Permit at most one
    # native frame of quantization at the handoff, capped for sparse inputs.
    tolerance = min(20.0, times[a + 1] - times[a])
    for t, sample in samples:
        who = sample.get("player_uid")
        raw_ids = sample.get("evidence_ids", ())
        radius = sample.get("radius_percent", 0)
        center = sample.get("center")
        if (
            t not in index
            or t in seen
            or sample.get("video_ms") != t
            or sample.get("method") != "named_hud_and_minimap_spike"
            or not 0 < radius <= 1.25 * diameter
            or not valid_point(center)
            or sample.get("hud_badge_score", 0) < 0.63
            or teams.get(who) != team
            or not isinstance(raw_ids, (tuple, list))
            or len(raw_ids) < 2
            or not all(isinstance(oid, str) and oid for oid in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)
            or evidence.intersection(raw_ids)
        ):
            return False
        holder = next(
            (p for p in frames[index[t]]["players"] if p["player_uid"] == who), None
        )
        if (
            not holder
            or holder.get("life_state") != "alive"
            or holder.get("identity_conflict")
        ):
            return False
        seen.add(t)
        evidence.update(raw_ids)
        j = bisect_left(ticks, t)
        near = min(ticks[max(0, j - 1) : j + 1], key=lambda x: abs(x - t))
        point, did, dets = by_time[near]
        match = abs(t - near) <= 75 and dist(point, center) <= radius
        if who != uid:
            # The target's badge must extend to the actual rendezvous. The new
            # holder never counts as positive evidence for the target.
            if (
                not match
                or end - t > min(500, 0.10 * (end - start))
                or last_target is None
                or (
                    trailing
                    and (
                        who != trailing[-1][1] or t - trailing[-1][0] > 200 + tolerance
                    )
                )
                or (not trailing and t - last_target > 300 + tolerance)
            ):
                return False
            peer = next(
                p for p in frames[index[near]]["players"] if p["player_uid"] == who
            )
            if (
                peer.get("life_state") != "alive"
                or peer.get("identity_conflict")
                or peer.get("position_source") not in ("observed", "tracked")
                or not anchored_measurements(
                    timeline, index[near], peer, diameter=diameter
                )
                or dist(peer["position"], point) > diameter
                or dist(peer["position"], center) > radius
            ):
                return False
            trailing.append((t, who))
            continue
        if trailing:
            return False
        last_target = t
        if not match:
            continue
        hits[near] = raw_ids
        if near not in free:
            continue
        owners = {
            oid
            for p in frames[index[near]]["players"]
            for oid in p.get("observation_ids", ())
        }
        alternatives = [
            oid
            for pt, oid, _, _ in opts[near]
            if oid not in owners
            and dets[oid].get("detector_score", 0) >= 0.5
            and dist(pt, center) <= radius
        ]
        if alternatives != [did]:
            continue
        independent.add(near)
        if dist(center, states[index[t]]["position"]) > 1.5 * radius:
            far.add(near)
        if near in remaining:
            slot.add(near)
    if trailing and len(trailing) < 2:
        return False
    n = len(samples) - len(trailing)
    report.update(
        carrier_readings=n,
        carrier_matches=len(hits),
        free_nodes=len(free),
        unique_near_badge=len(independent),
        far_badge=len(far),
        remaining_slot=len(slot),
        transfer_excluded=len(trailing),
    )
    if (
        len(hits) < max(8, 0.20 * len(ticks), 0.85 * n)
        or len(independent) < 0.60 * n
        or max(independent) - min(independent) < 0.65 * (end - start)
        or len(far) < 4
        or max(far) - min(far) < 400
        or len(slot) < 4
        or max(slot) - min(slot) < 400
        or not slot.intersection(far)
    ):
        return False
    report["carrier_support_ids"] = [
        oid for x in sorted(independent) for oid in hits[x]
    ]
    return True
