"""Conservative observer-only hypotheses across sparse identity windows."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
import math
from src.vod_enrichment.trajectory_route_appearance import valid
from src.vod_enrichment.trajectory_v2 import (
    MAX_SAMPLE_GAP,
    SPEED,
    movement_boundaries,
    pov_eligibility,
)

SUPPORTED = {
    "v2_bracket",
    "v2_visible_team_group",
    "v2_track_assignment",
    "v2_last_or_next_location",
    "vacated_prior_site",
    "expired_observer_prior",
    "unsupported_identity_prior",
    "occluded_peer_prediction",
}


def windows(states, times):
    """Use stable flanking runs. Short, tracked-only islands may be wrong."""
    runs = []
    for i, p in enumerate(states):
        if (
            p.get("method") != "v2_track_assignment"
            or not p.get("observation_ids")
            or not p.get("position")
        ):
            continue
        if not runs or times[i] - times[runs[-1][-1]] > 450:
            runs.append([])
        runs[-1].append(i)
    strong = [
        run
        for run in runs
        if times[run[-1]] - times[run[0]] >= 650
        and (
            times[run[-1]] - times[run[0]] >= 2000
            or any(states[i]["position_source"] == "observed" for i in run)
        )
    ]
    for left, right in pairwise(strong):
        a, b = left[-1], right[0]
        if not 1500 <= times[b] - times[a] <= 45000:
            continue
        hits = [
            i
            for i in range(a, b + 1)
            if states[i].get("method") == "v2_track_assignment"
        ]
        gap = max(times[j] - times[i] for i, j in pairwise(hits))
        if gap >= 1200:
            yield a, b


def nodes(o, frame, team, teams, uid):
    """A teammate's center is spatial context only. Ownership never transfers."""
    eligible = pov_eligibility(o, teams)
    owned = {
        did: p["player_uid"]
        for p in frame["players"]
        if p["position_source"] in ("observed", "tracked")
        for did in p["observation_ids"]
    }
    candidates = []
    for d in o["detections"]:
        did = d["detection_id"]
        owner = owned.get(did)
        color = d.get("visual_team_uid")
        if color is None:
            color = teams.get(owner)
        if color != team or owner is not None and teams[owner] != team:
            continue
        if did in eligible and uid not in eligible[did]:
            continue
        if "pov_uids" in d and uid not in d["pov_uids"]:
            continue
        xy = d["center_plot"]
        if not all(0 <= v <= 100 for v in xy):
            continue
        candidates.append((xy, did, owner))
    return [
        (
            xy,
            did,
            owner,
            any(k != did and math.dist(xy, z) <= 6 for z, k, _ in candidates),
        )
        for xy, did, owner in candidates
    ]


def solve(layers):
    """Find a connected minimum-cost path ending at a fixed observation."""
    # Allow one or more missing detections up to the V2 sampling limit.
    costs = [[(0.0, None) for _ in layers[0][1]]]
    for i, (t, options) in enumerate(layers[1:], 1):
        row = []
        for xy, did, owner, close in options:
            choices = []
            for j in range(i - 1, -1, -1):
                dt = t - layers[j][0]
                if dt > MAX_SAMPLE_GAP:
                    break
                for k, (cost, _) in enumerate(costs[j]):
                    if not math.isfinite(cost):
                        continue
                    dist = math.dist(layers[j][1][k][0], xy)
                    if dist > dt * SPEED:
                        continue
                    choices.append(
                        (
                            cost
                            + (i - j - 1) * 2
                            + dist * dist * 30 / dt
                            + (0 if close else 0.6)
                            + (0.25 if owner else 0),
                            (j, k),
                        )
                    )
            row.append(min(choices, default=(math.inf, None)))
        costs.append(row)
    if not math.isfinite(costs[-1][0][0]):
        return []
    path = []
    i, k = len(layers) - 1, 0
    while True:
        path.append((layers[i][0], *layers[i][1][k]))
        if not i:
            return path[::-1]
        i, k = costs[i][k][1]


def repair(raw, route, *, source=None, alternatives=False):
    """Edit a private candidate in place after evaluating all original windows."""
    if raw.get("minimap_team_uid") is not None:
        return []
    frames = route["frames"]
    if (
        not frames
        or route["roster"] != raw["roster"]
        or raw["coordinate_space"] != "plot_percent"
        or len(frames) != len(raw["frames"])
        or any(
            a["round_uid"] != frames[0]["round_uid"]
            or a["round_uid"] != b["round_uid"]
            or a["video_ms"] != b["video_ms"]
            for a, b in zip(frames, raw["frames"])
        )
    ):
        raise ValueError("Mismatched round or native grid")
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    order = [p["player_uid"] for p in frames[0]["players"]]
    if not all(teams.values()) or any(
        len(f["players"]) != len(teams)
        or {p["player_uid"] for p in f["players"]} != set(teams)
        or [p["player_uid"] for p in f["players"]] != order
        for f in frames
    ):
        raise ValueError("Invalid observer roster")
    times = [f["video_ms"] for f in frames]
    index = {t: i for i, t in enumerate(times)}
    if any(b <= a for a, b in pairwise(times)):
        raise ValueError("Unordered frames")
    barriers = list(movement_boundaries(raw, times, index, teams))
    if any(o["video_ms"] not in index for o in raw["observations"]) or any(
        a["video_ms"] >= b["video_ms"] for a, b in pairwise(raw["observations"])
    ):
        raise ValueError("Unaligned observations")
    obs = {
        o["video_ms"]: o
        for o in raw["observations"]
        if o.get("view_valid") and not o.get("cut")
    }
    cuts = [
        o["video_ms"]
        for o in raw["observations"]
        if o.get("cut") or not o.get("view_valid")
    ]
    ticks = sorted(obs)
    audit = []
    proposals = []
    surface = None
    for slot, p0 in enumerate(frames[0]["players"]):
        uid = p0["player_uid"]
        states = [f["players"][slot] for f in frames]
        if any(p["player_uid"] != uid for p in states):
            raise ValueError("Unstable roster order")
        if alternatives:
            from .alternatives import proposals as alternatives_for

            proposed = alternatives_for(states, times, obs, uid, teams[uid])
        else:
            proposed = ((a, b, "corridor", set()) for a, b in windows(states, times))
        for a, b, kind, witnesses in proposed:
            ta, tb = times[a], times[b]
            rec = dict(uid=uid, start=ta, end=tb, status="boundary")
            if alternatives:
                rec["kind"] = kind
            audit.append(rec)
            if (
                any(u == uid and ta < t <= tb for u, t in barriers)
                or any(ta <= t <= tb for t in cuts)
                or any(
                    times[i] - times[i - 1] > MAX_SAMPLE_GAP
                    for i in range(a + 1, b + 1)
                )
                or len(
                    {
                        p["life_segment_id"]
                        for p in states[a : b + 1]
                        if p.get("life_segment_id") is not None
                    }
                )
                > 1
                or any(
                    not valid(frames[i])
                    or not valid(raw["frames"][i])
                    or states[i]["life_state"] != "alive"
                    or states[i].get("method") not in SUPPORTED
                    or states[i].get("identity_conflict")
                    or states[i].get("position_region")
                    or states[i].get("camera_gap_estimate")
                    or states[i].get("verified_life_return")
                    or states[i].get("verified_displacement")
                    or states[i].get("boundary_reason")
                    not in (None, "unsupported_prior_reacquisition")
                    for i in range(a, b + 1)
                )
            ):
                continue

            def edge(i):
                return times[i], [
                    (states[i]["position"], states[i]["observation_ids"][0], uid, True)
                ]

            layers = [edge(a)]
            for t in ticks[bisect_right(ticks, ta) : bisect_left(ticks, tb)]:
                options = nodes(obs[t], frames[index[t]], teams[uid], teams, uid)
                if alternatives:
                    options = [v for v in options if v[2] != uid]
                    if any(v[1] in witnesses for v in options):
                        options = [v for v in options if v[1] in witnesses]
                layers.append((t, options))
            layers.append(edge(b))
            path = solve(layers)
            rec.update(status="disconnected", n=len(layers), hits=len(path))
            if not path:
                continue
            samples = path[1:-1]
            if not samples:
                continue
            crowd = sum(close for _, _, _, _, close in samples) / len(samples)
            gaps = [
                math.dist(xy, states[index[t]]["position"])
                for t, xy, _, _, _ in samples
                if states[index[t]]["position"]
            ]
            rec.update(
                status="weak",
                crowd=crowd,
                delta=max(gaps, default=0),
                fraction=sum(d > 8 for d in gaps) / len(samples),
            )
            if alternatives:
                rec["witnesses"] = sum(did in witnesses for _, _, did, _, _ in samples)
                if kind == "concurrent" and rec["witnesses"] < 4:
                    continue
            if (
                (crowd < 0.4 and kind != "concurrent")
                or len(path) < 0.75 * len(layers)
                or rec["delta"] < 10
                or rec["fraction"] < 0.2
            ):
                continue
            # The original corridor pass protects sustained portrait votes.
            # Only the explicit contradictory-evidence pass may revisit them.
            direct = [
                times[i]
                for i in range(a + 1, b)
                if states[i]["position_source"] == "observed"
            ]
            if not alternatives and any(t1 - t0 < 350 for t0, t1 in pairwise(direct)):
                rec.update(status="protected")
                continue
            if alternatives:
                from src.vod_enrichment.trajectory_route_surface import (
                    registered_artwork,
                )

                if surface is None:
                    surface = registered_artwork(source)
                if not surface or any(
                    surface.distance_at(xy) > 1.5 for _, xy, _, _, _ in path
                ):
                    rec.update(status="off_map")
                    continue
            rec.update(status="proposed")
            proposals.append((states, path, rec))
    for states, path, rec in proposals:
        if any(
            other is not rec
            and teams[other["uid"]] == teams[rec["uid"]]
            and max(rec["start"], other["start"]) < min(rec["end"], other["end"])
            for _, _, other in proposals
        ):
            rec.update(status="competing_window")
            continue
        rec.update(status="applied", support_count=len(path), replaced_direct=0)
        for left, right in pairwise(path):
            t0, x0, id0, u0, _ = left
            t1, x1, id1, u1, _ = right
            for i in range(index[t0] + 1, min(index[t1] + 1, index[rec["end"]])):
                p = states[i]
                w = (times[i] - t0) / (t1 - t0)
                xy = [x + w * (y - x) for x, y in zip(x0, x1)]
                uid = rec["uid"]
                rec["replaced_direct"] += int(
                    p["position_source"] in ("observed", "tracked")
                )
                for key in (
                    "identity_support_ids",
                    "rejected_prior_id",
                    "boundary_reason",
                    "predicted_peer_uid",
                    "offset_source",
                    "occlusion_anchors",
                    "motion_model",
                ):
                    p.pop(key, None)
                radius = min(
                    142.0,
                    2.0 + SPEED * min(times[i] - rec["start"], rec["end"] - times[i]),
                )
                p.update(
                    position=xy,
                    method="visual_team_corridor",
                    position_source="interpolated",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=[id0, id1],
                    identity_candidates=sorted({uid, u0, u1} - {None}),
                    uncertainty=dict(radius_percent=radius),
                    break_before=False,
                )
    if source is not None and not alternatives:
        from .excursions import repair_excursions

        audit.extend(repair_excursions(raw, route, source))
    return audit
