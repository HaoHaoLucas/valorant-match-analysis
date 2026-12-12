"""Recover a short, visually supported approach to a named reacquisition after a cut."""

from itertools import pairwise
import math
from .excursions import runs, ELIGIBLE
from src.vod_enrichment.trajectory_route_appearance import valid
from src.vod_enrichment.trajectory_v2 import MAX_SAMPLE_GAP, SPEED, movement_boundaries
from src.vod_enrichment.trajectory_route_surface import registered_artwork


def proposals(states, times):
    for weak, strong in pairwise(runs(states, times)):
        i, j = weak[0], strong[0]
        if (
            len(weak) > 3
            or times[weak[-1]] - times[i] > 180
            or times[strong[-1]] - times[j] < 600
            or sum(states[k]["position_source"] == "observed" for k in strong) < 3
            or not 900 <= times[j] - times[i] <= 10000
            or math.dist(states[i]["position"], states[j]["position"]) < 13
        ):
            continue
        ids = {states[k]["observation_ids"][0] for k in weak}
        a = i
        while (
            a > 0
            and states[a - 1].get("position_source") == "prior_only"
            and set(states[a - 1].get("support_ids", ())) & ids
        ):
            a -= 1
        if times[i] - times[a] < 500:
            continue
        if a and states[a - 1].get("position"):
            continue
        yield a, i, j


def approach(states, frames, times, a, i, b, obs, uid, teams):
    """Require visual votes for an alternative even before the weak assignment."""
    from .repair import nodes, solve

    start, stop = states[i]["position"], states[b]["position"]
    ticks = {times[k]: k for k in range(a, b)}
    layers = []
    weak_ids = {
        did for k in range(a, b) for did in states[k].get("observation_ids", [])
    }
    seen = set()
    witnesses = {}
    for t, k in ticks.items():
        if t not in obs:
            continue
        o = obs[t]
        options = nodes(o, frames[k], teams[uid], teams, uid)
        options = [v for v in options if v[2] != uid and math.dist(v[0], start) > 8]
        viable = {v[1] for v in options}
        for d in o["detections"]:
            score = d.get("detector_score", 0)
            ident = d.get("visual_identity_scores", {}).get(uid, 0)
            did = d["detection_id"]
            if did in weak_ids:
                if not 0 < score < 0.4:
                    return
                seen.add(did)
            if d.get("visual_team_uid") != teams[uid]:
                continue
            if score >= 0.55 and math.dist(d["center_plot"], start) < 2:
                return
            if (
                did in viable
                and -2000 <= t - times[i] <= 1000
                and math.dist(d["center_plot"], stop) <= 8
                and score >= 0.5
                and ident >= 0.2
            ):
                witnesses[did] = t
        layers.append((t, options))
    if not weak_ids or seen != weak_ids or len(witnesses) < 2 or not layers:
        return
    if layers[0][0] - times[a] > MAX_SAMPLE_GAP:
        return
    layers.append((times[b], [(stop, states[b]["observation_ids"][0], uid, True)]))
    path = solve(layers)
    if not path or len(path) < 0.8 * len(layers):
        return
    hits = [t for t, _, did, _, _ in path if did in witnesses]
    if len(hits) < 2 or hits[-1] - hits[0] < 100 or hits[0] > times[i]:
        return
    return path, hits


def samples(times, a, b, path):
    j = 0
    for k in range(a, b):
        while j + 2 < len(path) and path[j + 1][0] <= times[k]:
            j += 1
        t, x, m, u, _ = path[j]
        t2, y, n, v, _ = path[j + 1]
        w = max(0, (times[k] - t) / (t2 - t))
        yield [z + (h - z) * w for z, h in zip(x, y)], [m, n], {u, v} - {None}


def repair_reacquisition(raw, route, source):
    if raw.get("minimap_team_uid") is not None:
        return []
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    movement = list(
        movement_boundaries(raw, times, {t: i for i, t in enumerate(times)}, teams)
    )
    obs = {
        o["video_ms"]: o
        for o in raw["observations"]
        if o.get("view_valid") and not o.get("cut")
    }
    cuts = [
        o["video_ms"]
        for o in raw["observations"]
        if not o.get("view_valid") or o.get("cut")
    ]
    audit = []
    surface = None
    for slot, p0 in enumerate(frames[0]["players"]):
        uid = p0["player_uid"]
        states = [f["players"][slot] for f in frames]
        for a, i, b in proposals(states, times):
            rec = dict(
                uid=uid,
                kind="reacquisition",
                start=times[a],
                end=times[b],
                status="boundary",
            )
            audit.append(rec)
            if (
                any(times[a] <= t <= times[b] for t in cuts)
                or any(u == uid and times[a] <= t <= times[b] for u, t in movement)
                or len({p.get("life_segment_id") for p in states[a : b + 1]}) > 1
                or any(
                    not valid(frames[k])
                    or not valid(raw["frames"][k])
                    or (k > a and times[k] - times[k - 1] > MAX_SAMPLE_GAP)
                    or states[k]["life_state"] != "alive"
                    or states[k].get("method") not in ELIGIBLE
                    or any(
                        states[k].get(f)
                        for f in (
                            "identity_conflict",
                            "position_region",
                            "camera_gap_estimate",
                            "verified_life_return",
                            "verified_displacement",
                        )
                    )
                    or states[k].get("boundary_reason")
                    not in (None, "unsupported_prior_reacquisition")
                    for k in range(a, b + 1)
                )
            ):
                continue
            rec.update(status="insufficient_evidence")
            candidate = approach(states, frames, times, a, i, b, obs, uid, teams)
            if not candidate:
                continue
            path, hits = candidate
            seq = list(samples(times, a, b, path))
            if surface is None:
                surface = registered_artwork(source)
            rec.update(status="off_map")
            if not surface or any(
                not all(0 <= c <= 100 for c in xy) or surface.distance_at(xy) > 1.5
                for xy, _, _ in seq
            ):
                continue
            rec.update(
                status="applied",
                witnesses=len(hits),
                frames=len(seq),
                replaced_direct=0,
            )
            for k, (xy, ids, peers) in enumerate(seq, a):
                t = times[k]
                p = states[k]
                rec["replaced_direct"] += int(
                    p["position_source"] in ("observed", "tracked")
                )
                for field in (
                    "identity_support_ids",
                    "predicted_peer_uid",
                    "rejected_prior_id",
                    "boundary_reason",
                    "motion_model",
                    "offset_source",
                    "occlusion_anchors",
                ):
                    p.pop(field, None)
                p.update(
                    position=xy,
                    method="visual_reacquisition",
                    position_source="extrapolated",
                    identity_status="ambiguous",
                    observation_ids=[],
                    identity_candidates=sorted(peers | {uid}),
                    support_ids=ids,
                    uncertainty=dict(
                        radius_percent=min(142, 6 + SPEED * (times[b] - t))
                    ),
                    break_before=k == a,
                )
    return audit
