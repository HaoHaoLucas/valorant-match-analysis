"""Team-supported hypotheses for long, purely interpolated observer gaps."""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
import math
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_alternative_guards import protected_player
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED, movement_boundaries, pov_eligibility


def nodes(o, frame, team, teams, uid):
    """A teammate's center is spatial context only. Ownership never transfers."""
    eligible = pov_eligibility(o, teams)
    owned = {
        did: p["player_uid"]
        for p in frame["players"]
        if p["position_source"] in ("observed", "tracked")
        for did in p["observation_ids"]
    }
    disputed = {
        did
        for p in frame["players"]
        if p.get("identity_conflict")
        for did in p.get("observation_ids", ())
    }
    candidates = []
    for d in o["detections"]:
        did = d["detection_id"]
        owner = owned.get(did)
        if (
            did in disputed
            or uid in d.get("suppressed_uids", ())
            or d.get("shared_uids")
            and uid not in d["shared_uids"]
            or d.get("native_arc_evidence", {}).get("team_uid", team) != team
            or d.get("named_pov_evidence", {}).get("player_uid", uid) != uid
        ):
            continue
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


def _penalty(owner, close):
    return (0 if close else 0.6) + (0.25 if owner else 0)


def _shortest(layers, *, max_gap=MAX_SAMPLE_GAP):
    """Dynamic programming from a fixed endpoint, retaining all prefix costs."""
    # Allow one or more missing detections up to the V2 sampling limit.
    costs = [[(0.0, None) for _ in layers[0][1]]]
    for i, (t, options) in enumerate(layers[1:], 1):
        row = []
        for xy, did, owner, close in options:
            choices = []
            for j in range(i - 1, -1, -1):
                dt = t - layers[j][0]
                if dt > max_gap:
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
                            + _penalty(owner, close),
                            (j, k),
                        )
                    )
            row.append(min(choices, default=(math.inf, None)))
        costs.append(row)
    return costs


def solve(layers, *, max_gap=MAX_SAMPLE_GAP):
    """Find a connected minimum-cost path ending at a fixed observation."""
    costs = _shortest(layers, max_gap=max_gap)
    if not math.isfinite(costs[-1][0][0]):
        return []
    path = []
    i, k = len(layers) - 1, 0
    while True:
        path.append((layers[i][0], *layers[i][1][k]))
        if not i:
            return path[::-1]
        i, k = costs[i][k][1]


def _rival_margin(layers, path, diameter):
    """Cost of the cheapest route that leaves the chosen icon's neighbourhood."""
    prefix = _shortest(layers)
    suffix = _shortest([(-t, opts) for t, opts in reversed(layers)])[::-1]
    best = prefix[-1][0][0]
    terminal = _penalty(*layers[-1][1][0][2:])
    rival = math.inf
    j = 0
    for i, (t, opts) in enumerate(layers[1:-1], 1):
        while path[j + 1][0] < t:
            j += 1
        ta, xa = path[j][:2]
        tb, xb = path[j + 1][:2]
        ref = [x + (y - x) * (t - ta) / (tb - ta) for x, y in zip(xa, xb)]
        for k, (xy, _, owner, close) in enumerate(opts):
            if math.dist(xy, ref) <= diameter:
                continue
            # Both passes charge arrival at this node, neither charges the end.
            cost = prefix[i][k][0] + suffix[i][k][0] - _penalty(owner, close) + terminal
            rival = min(rival, cost)
    return rival - best if math.isfinite(rival) else None


def path_is_unique(layers, path, diameter, uid, obs, teams, inside, rec):
    """A missing layer may not conceal a conflicting named observation."""
    chosen = {t: did for t, _, did, _, _ in path}
    if any(
        obs[t].get("pov_nameplate", {}).get("player_uid") == uid
        and any(
            allowed == {uid} and chosen.get(t) != did
            for did, allowed in pov_eligibility(obs[t], teams).items()
        )
        for t in inside
    ):
        rec["status"] = "named_pov_conflict"
        return False
    margin = _rival_margin(layers, path, diameter)
    rec["rival_cost_margin"] = margin
    # Do not choose between distinct paths on input ordering or a
    # difference no larger than the cost of one ownership decision.
    if margin is not None and margin <= 0.25 + 1e-9:
        rec["status"] = "competing_path"
        return False
    return True


def _windows(states, times):
    """Keep every direct or group measurement, including a single shared edge."""

    def bracket(i):
        p = states[i]
        return (
            p.get("method") == "v2_bracket"
            and p.get("position_source") == "interpolated"
            and p.get("identity_status") == "ambiguous"
            and not p.get("observation_ids")
            and p.get("position") is not None
        )

    for eligible, run in groupby(range(len(states)), bracket):
        if not eligible:
            continue
        indices = list(run)
        a, b = indices[0] - 1, indices[-1] + 1
        if a < 0 or b >= len(times) or not 5000 <= times[b] - times[a] <= 45000:
            continue
        edges = (states[a], states[b])
        if all(
            p.get("method") in ("v2_track_assignment", "v2_visible_team_group")
            and p.get("observation_ids")
            and p.get("position") is not None
            for p in edges
        ) and any(p["method"] == "v2_track_assignment" for p in edges):
            yield a, b


def _blocked(raw, frames, states, times, a, b):
    # A shared left edge sometimes already has a break at the first bracket
    # frame. Preserve that flag. Never span a break inside the bracket.
    for i in range(a, b + 1):
        p = states[i]
        if (
            not valid_minimap_frame(frames[i])
            or not valid_minimap_frame(raw["frames"][i])
            or p.get("life_state") != "alive"
            or p.get("life_segment_id") != states[a].get("life_segment_id")
            or protected_player(p)
            or p.get("identity_conflict")
            or p.get("position_region")
            or p.get("camera_gap_estimate")
            or p.get("boundary_reason")
            or (i > a and times[i] - times[i - 1] > MAX_SAMPLE_GAP)
            or (
                i > a
                and p.get("break_before")
                and not (i == a + 1 and states[a]["method"] == "v2_visible_team_group")
            )
        ):
            return True
    return False


def _support(
    path, layers, observations, frames, states, index, uid, teams, diameter, report
):
    samples = path[1:-1]
    if not samples or len(path) < 0.9 * len(layers):
        return False
    crowd = peers = far = 0
    witnesses = []
    maximum = 0
    for t, xy, did, owner, close in samples:
        i = index[t]
        delta = math.dist(xy, states[i]["position"])
        maximum = max(maximum, delta)
        far += delta > 8
        crowd += close
        if any(
            p["player_uid"] != uid
            and teams[p["player_uid"]] == teams[uid]
            and p["life_state"] == "alive"
            and not p.get("identity_conflict")
            and p.get("position_source") in ("observed", "tracked")
            and p.get("observation_ids")
            and p.get("position") is not None
            and math.dist(xy, p["position"]) <= diameter
            for p in frames[i]["players"]
        ):
            peers += 1
        if owner is None:
            det = next(
                d for d in observations[t]["detections"] if d["detection_id"] == did
            )
            votes = det.get("visual_identity_scores", {})
            if (
                det.get("detector_score", 0) >= 0.5
                and votes.get(uid, 0) >= 0.45
                and votes[uid]
                > max((v for name, v in votes.items() if name != uid), default=0)
                and not det.get("shared_uids")
                and not any(
                    did in p.get("observation_ids", ()) for p in frames[i]["players"]
                )
            ):
                witnesses.append((t, did))
    n = len(samples)
    report.update(
        crowd=crowd / n,
        nearby_peers=peers / n,
        far_fraction=far / n,
        max_delta=maximum,
        witnesses=len(witnesses),
        witness_times_ms=[t for t, _ in witnesses],
    )
    return (
        crowd >= 0.75 * n
        and peers >= 0.9 * n
        and far >= 0.2 * n
        and maximum >= 10
        and len({did for _, did in witnesses}) >= 2
    )


def _carrier_support(
    raw, path, observations, frames, index, uid, team, diameter, report
):
    """Verify an unclaimed path against independent badge readings, never fit to them."""
    if report.get("far_fraction", 0) < 0.2 or report.get("max_delta", 0) < 10:
        return False
    samples = raw.get("spike_carrier_samples", {})
    if not samples:
        return False
    times = []
    quality = []
    points = {}
    for t, xy, did, owner, _ in path[1:-1]:
        if owner is not None or any(
            did in p.get("observation_ids", ()) for p in frames[index[t]]["players"]
        ):
            return False
        det = next(d for d in observations[t]["detections"] if d["detection_id"] == did)
        if det.get("shared_uids") or det.get("visual_team_uid") != team:
            return False
        times.append(t)
        points[t] = xy
        quality.append(det.get("detector_score", 0))
    if not quality or median(quality) < 0.75:
        return False
    start, end = path[0][0], path[-1][0]
    hits, seen, evidence = {}, set(), set()
    for stamp, sample in samples.items():
        t = float(stamp)
        if not sample or not start < t < end:
            continue
        if (
            t not in index
            or sample.get("video_ms") != t
            or sample.get("method") != "named_hud_and_minimap_spike"
            or sample.get("player_uid") != uid
            or sample.get("hud_badge_score", 0) < 0.63
            or not 0 < sample.get("radius_percent", 0) <= 1.25 * diameter
            or not sample.get("evidence_ids")
            or not valid_point(sample.get("center"))
        ):
            return False
        if t in seen or evidence.intersection(sample["evidence_ids"]):
            return False
        evidence.update(sample["evidence_ids"])
        i = bisect_left(times, t)
        nearest = min(times[max(i - 1, 0) : i + 1], key=lambda v: abs(v - t))
        seen.add(t)
        if (
            abs(t - nearest) <= 75
            and math.dist(points[nearest], sample["center"]) <= sample["radius_percent"]
        ):
            hits[nearest] = sample["evidence_ids"]
    report.update(carrier_readings=len(seen), carrier_matches=len(hits))
    if len(hits) < max(8, 0.2 * len(times), 0.85 * len(seen)) or max(hits) - min(
        hits
    ) < 0.6 * (end - start):
        return False
    report["carrier_support_ids"] = [oid for ids in hits.values() for oid in ids]
    return True


def carrier_conflict(raw, uid, changes):
    """A sustained independent badge for the target can veto any spatial hypothesis."""
    positions = {p["video_ms"]: p["replacement"].get("position") for p in changes}
    far = set()
    evidence = set()
    for stamp, badge in raw.get("spike_carrier_samples", {}).items():
        t = float(stamp)
        xy = positions.get(t)
        if (
            not badge
            or xy is None
            or badge.get("video_ms") != t
            or badge.get("player_uid") != uid
            or badge.get("method") != "named_hud_and_minimap_spike"
            or badge.get("hud_badge_score", 0) < 0.63
            or not valid_point(badge.get("center"))
            or not 0 < badge.get("radius_percent", 0) <= 8
            or not badge.get("evidence_ids")
            or evidence.intersection(badge["evidence_ids"])
        ):
            continue
        evidence.update(badge["evidence_ids"])
        if math.dist(xy, badge["center"]) > 1.5 * badge["radius_percent"]:
            far.add(t)
    return len(far) >= 3 and max(far) - min(far) >= 200


def valid_point(xy):
    return (
        isinstance(xy, (list, tuple))
        and len(xy) == 2
        and all(isinstance(v, (int, float)) and 0 <= v <= 100 for v in xy)
    )


def _updates(states, times, index, path, a, b, window, surface):
    uid = states[a]["player_uid"]
    updates = []
    for left, right in pairwise(path):
        t0, x0, id0, u0, _ = left
        t1, x1, id1, u1, _ = right
        ids0 = states[a]["observation_ids"] if t0 == times[a] else [id0]
        ids1 = states[b]["observation_ids"] if t1 == times[b] else [id1]
        for i in range(index[t0] + 1, min(index[t1] + 1, b)):
            w = (times[i] - t0) / (t1 - t0)
            xy = [x + w * (y - x) for x, y in zip(x0, x1)]
            if surface.distance_at(xy) > 1.5:
                return []
            state = dict(states[i])
            state.pop("navigation", None)
            state.update(
                position=xy,
                method="team_supported_bracket",
                identity_candidates=sorted({uid, u0, u1} - {None}),
                support_ids=ids0 + ids1,
                uncertainty=dict(
                    radius_percent=min(
                        142.0,
                        2.0 + SPEED * min(times[i] - times[a], times[b] - times[i]),
                    )
                ),
            )
            updates.append(
                dict(
                    video_ms=times[i],
                    player_uid=uid,
                    replacement=state,
                    window_id=window,
                )
            )
    return updates


def observer_timeline(raw, routes):
    """Validate observer inputs before any path search or identity lookup."""
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    index = {t: i for i, t in enumerate(times)}
    teams = {p["player_uid"]: p["team_uid"] for p in routes["roster"]}
    if (
        not frames
        or not teams
        or not all(teams.values())
        or raw["roster"] != routes["roster"]
        or raw["coordinate_space"] != "plot_percent"
        or routes.get("coordinate_space", "plot_percent") != "plot_percent"
        or any(raw.get(k) != routes.get(k) for k in ("asset_id", "map_uid"))
        or raw.get("provenance", {}).get("media_sha256")
        != routes.get("provenance", {}).get("upstream", {}).get("media_sha256")
        or len(frames) != len(raw["frames"])
        or any(a >= b for a, b in pairwise(times))
        or any(
            f["round_uid"] != frames[0]["round_uid"]
            or f["round_uid"] != r["round_uid"]
            or f["video_ms"] != r["video_ms"]
            for f, r in zip(frames, raw["frames"])
        )
    ):
        raise ValueError("Mismatched observer timeline")
    entries = raw["observations"]
    if any(
        o["video_ms"] not in index
        or o.get("round_uid", frames[0]["round_uid"]) != frames[0]["round_uid"]
        for o in entries
    ) or any(o["video_ms"] >= p["video_ms"] for o, p in pairwise(entries)):
        raise ValueError("Unaligned team observations")
    obs = {o["video_ms"]: o for o in entries}
    ticks = list(obs)
    barriers = set(movement_boundaries(raw, times, index, teams))
    ordered = [p["player_uid"] for p in frames[0]["players"]]
    if (
        len(ordered) != len(teams)
        or set(ordered) != set(teams)
        or any([p["player_uid"] for p in f["players"]] != ordered for f in frames)
    ):
        raise ValueError("Unstable observer order")
    return frames, times, index, teams, obs, ticks, barriers


def propose_team_paths(raw, routes, *, surface, _timeline=None, carrier_overlap=False):
    """Return atomic alternatives. A nearby teammate never confers an identity."""
    reports, proposals = [], []
    result = dict(windows=reports, proposals=proposals)
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return result
    timeline = _timeline or observer_timeline(raw,routes)
    frames, times, index, teams, obs, ticks, barriers = timeline
    pending = []
    for slot, first in enumerate(frames[0]["players"]):
        uid = first["player_uid"]
        states = [frame["players"][slot] for frame in frames]
        for a, b in _windows(states, times):
            ta, tb = times[a], times[b]
            rec = dict(player_uid=uid, start_ms=ta, end_ms=tb, status="boundary")
            reports.append(rec)
            inside = ticks[bisect_right(ticks, ta) : bisect_left(ticks, tb)]
            if (
                _blocked(raw, frames, states, times, a, b)
                or any(
                    not anchored_measurements(timeline, i, states[i])
                    for i in (a, b)
                    if states[i]["method"] == "v2_track_assignment"
                )
                or any(
                    uid in det.get("suppressed_uids", ())
                    for i in (a, b)
                    if states[i]["method"] == "v2_visible_team_group"
                    for det in obs.get(times[i], {}).get("detections", ())
                    if det["detection_id"] in states[i]["observation_ids"]
                )
                or any(u == uid and ta < t <= tb for u, t in barriers)
                or any(
                    obs[t].get("cut") or not valid_minimap_frame(obs[t])
                    for t in ticks[bisect_left(ticks, ta) : bisect_right(ticks, tb)]
                )
            ):
                continue

            def edge(i):
                return times[i], [
                    (states[i]["position"], states[i]["observation_ids"][0], uid, True)
                ]

            layers = [edge(a)]
            for t in inside:
                options = nodes(obs[t], frames[index[t]], teams[uid], teams, uid)
                layers.append(
                    (t, [v for v in options if surface.distance_at(v[0]) <= 1.5])
                )
            layers.append(edge(b))
            path = solve(layers)
            rec.update(status="insufficient_support", ticks=len(layers), hits=len(path))
            # One icon diameter at the measured crop scale, in map units.
            width = obs[inside[0]].get("roi_px", [0, 0, 0])[2] if inside else 0
            diameter = raw.get("avatar_diameter_px", 0) * 100 / width if width else 0
            if not 0 < diameter <= 8:
                continue
            crowd = _support(
                path, layers, obs, frames, states, index, uid, teams, diameter, rec
            )
            if crowd and any(
                states[i]["method"] == "v2_track_assignment"
                and states[i].get("identity_status") == "assigned"
                for i in (a, b)
            ):
                rec["support"] = "crowd"
            elif all(
                states[i]["method"] == "v2_track_assignment" for i in (a, b)
            ) and _carrier_support(
                raw, path, obs, frames, index, uid, teams[uid], diameter, rec
            ):
                rec["support"] = "named_carrier"
            elif carrier_overlap:
                from .trajectory_carrier_overlap import carrier_overlap_support

                if not carrier_overlap_support(raw,timeline,states,a,b,path,layers,diameter,rec):
                    continue
                rec["support"]="carrier_overlap"
            else:
                continue
            if not path_is_unique(layers, path, diameter, uid, obs, teams, inside, rec):
                continue
            changes = _updates(
                states, times, index, path, a, b, len(reports) - 1, surface
            )
            if not changes:
                rec["status"] = "off_map"
                continue
            if carrier_conflict(raw, uid, changes):
                rec["status"] = "carrier_conflict"
                continue
            pending.append((rec, changes))
    for rec, changes in pending:
        if any(
            other is not rec
            and teams[other["player_uid"]] == teams[rec["player_uid"]]
            and max(other["start_ms"], rec["start_ms"])
            < min(other["end_ms"], rec["end_ms"])
            for other, _ in pending
        ):
            rec["status"] = "competing_window"
        else:
            rec["status"] = "proposed"
            proposals.extend(changes)
    result.update(
        considered=len(reports),
        proposed=sum(r["status"] == "proposed" for r in reports),
    )
    return result


def anchored_measurements(timeline, i, player, *, diameter=None):
    """Return the actual, contemporaneous support for a path endpoint.

    Another strong portrait near the endpoint cannot replace a missing or
    suppressed observation. A group location must be the original centroid
    of same-team measurements and name every direct owner.
    """
    frames, times, _, teams, observations, _, _ = timeline
    uid = player["player_uid"]
    ids = player.get("observation_ids", ())
    point = player.get("position")
    group = player.get("method") == "v2_visible_team_group"
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not valid_point(point)
        or player.get("life_state") != "alive"
        or player.get("identity_conflict")
        or player.get("verified_displacement")
        or player.get("verified_life_return")
    ):
        return ()
    if group:
        if not diameter or player.get("position_source") != "group_shared":
            return ()
    elif (
        player.get("method") != "v2_track_assignment"
        or player.get("position_source") not in ("observed", "tracked")
        or len(ids) != 1
    ):
        return ()
    tick = observations.get(times[i])
    if not tick or tick.get("cut") or not valid_minimap_frame(tick):
        return ()
    players = frames[i]["players"]
    owners = set()
    centers = []
    for did in ids:
        hits = [d for d in tick["detections"] if d["detection_id"] == did]
        if len(hits) != 1:
            return ()
        d = hits[0]
        xy = d.get("center_plot")
        claims = [p for p in players if did in p.get("observation_ids", ())]
        others = [p for p in claims if p["player_uid"] != uid]
        if (
            len(claims) != len(others) + 1
            or len(others) > int(group)
            or not valid_point(xy)
            or d.get("visual_team_uid") != teams[uid]
            or d.get("shared_uids")
            or d.get("casualty_evidence")
            or d.get("native_arc_evidence", {}).get("team_uid", teams[uid])
            != teams[uid]
            or d.get("named_pov_evidence", {}).get("player_uid", uid) != uid
            or ("pov_uids" in d and set(d["pov_uids"]) != {uid})
            or any(p["player_uid"] in d.get("suppressed_uids", ()) for p in claims)
        ):
            return ()
        for other in others:
            if (
                teams[other["player_uid"]] != teams[uid]
                or other.get("method") != "v2_track_assignment"
                or other.get("position_source") not in ("observed", "tracked")
                or other.get("life_state") != "alive"
                or other.get("identity_conflict")
                or other.get("observation_ids") != [did]
                or not valid_point(other.get("position"))
                or math.dist(other["position"], xy) > 0.5
            ):
                return ()
            owners.add(other["player_uid"])
        centers.append(xy)
    if group and (
        not owners
        or set(player.get("identity_candidates", ())) != owners | {uid}
        or any(math.dist(a, b) > diameter for a in centers for b in centers)
    ):
        return ()
    centroid = [sum(axis) / len(ids) for axis in zip(*centers)]
    if math.dist(point, centroid) > (1e-5 if group else 0.5):
        return ()
    return tuple(ids)
