"""Opt-in, video-only hypotheses for abrupt relocations in long V2 gaps."""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_displacements import (
    BIND_OVERVIEW,
    BIND_PORTALS,
)
from src.vod_enrichment.trajectory_route_surface import registered_artwork
from src.vod_enrichment.trajectory_v2 import (
    MAX_SAMPLE_GAP,
    SPEED,
    movement_boundaries,
    pov_eligibility,
)
from .reacquire import samples


def _witness(tick, frame, uid, teams):
    """Reject duplicate portraits, contested observations and conflicting evidence."""
    matches = [
        d
        for d in tick["detections"]
        if d.get("detector_score", 0) >= 0.5
        and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.25
    ]
    matches.sort(key=lambda d: d["visual_identity_scores"][uid], reverse=True)
    if (
        len(matches) > 1
        and matches[0]["visual_identity_scores"][uid]
        - matches[1]["visual_identity_scores"][uid]
        >= 0.4
    ):
        matches = matches[:1]
    if len(matches) != 1:
        return None
    d = matches[0]
    did = d["detection_id"]
    if (
        d.get("visual_team_uid") not in (None, teams[uid])
        or uid not in pov_eligibility(tick, teams).get(did, teams)
        or uid not in d.get("pov_uids", teams)
        or any(did in p.get("observation_ids", ()) for p in frame["players"])
    ):
        return None
    score = d["visual_identity_scores"][uid]
    return tick["video_ms"], d["center_plot"], did, None, score


def _trace(frames, states, obs, times, indices, uid, teams):
    anchor = indices[0]
    first = states[anchor]
    path = [(times[anchor], first["position"], first["observation_ids"][0], None, 1)]
    for k in indices[1:]:
        t = times[k]
        dt = abs(t - path[-1][0])
        if dt > MAX_SAMPLE_GAP:
            break
        if t not in obs:
            continue
        hit = _witness(obs[t], frames[k], uid, teams)
        if hit and dist(hit[1], path[-1][1]) <= dt * SPEED:
            path.append(hit)
    if (
        len(path) < 7
        or sum(v[-1] >= 0.65 for v in path[1:]) < 4
        or abs(path[-1][0] - path[0][0]) < 500
    ):
        return None
    return sorted(path)


def _named(state):
    return (
        state.get("method") == "v2_track_assignment"
        and state.get("observation_ids")
        and state.get("position_source") == "observed"
        and state.get("identity_status") == "assigned"
        and state.get("life_state") == "alive"
        and state.get("position") is not None
    )


def _nearby_anchor(frames, times, states, end, direction, gate):
    for i in range(end, -1 if direction < 0 else len(times), direction):
        state = states[i]
        if (
            abs(times[i] - times[end]) > 700
            or not valid_minimap_frame(frames[i])
            or state.get("life_state") != "alive"
            or state.get("life_segment_id") != states[end].get("life_segment_id")
            or (
                i != end
                and (
                    states[max(i, i - direction)].get("break_before")
                    or abs(times[i] - times[i - direction]) > 180
                )
            )
        ):
            break
        if _named(state) and dist(state["position"], gate) <= 8:
            return True
    return False


def _portal(frames, times, states, teams, a, b):
    """Require two independent teammate crossings at the same registered gate."""
    uid = states[a]["player_uid"]
    for name, enter, leave in BIND_PORTALS:
        if (
            dist(states[a]["position"], enter) > 4
            or dist(states[b]["position"], leave) > 8
        ):
            continue
        # A tracked endpoint alone cannot establish which player took the gate.
        if not (
            _nearby_anchor(frames, times, states, a, -1, enter)
            and _nearby_anchor(frames, times, states, b, 1, leave)
        ):
            continue
        arrivals = {}
        seen = {}
        for i in range(a, b):
            for q in frames[i]["players"]:
                peer = q["player_uid"]
                if q.get("life_state") != "alive" or q.get("verified_life_return"):
                    seen.pop(peer, None)
                    continue
                if peer == uid or teams[peer] != teams[uid] or not _named(q):
                    continue
                if dist(q["position"], enter) <= 4:
                    seen[peer] = i
                if (
                    peer in seen
                    and q.get("break_before")
                    and dist(q["position"], leave) <= 4
                    and times[i] - times[seen[peer]] <= 2500
                ):
                    arrivals[peer] = (i, q)
        if len(arrivals) < 2:
            continue
        # Estimate the split at the last observed peer arrival. The exact time
        # inside this crowded window is unknown, so preserve ambiguous identity.
        split, peer = max(arrivals.values(), key=lambda p: p[0])
        if (
            split <= a + 1
            or dist(peer["position"], states[b]["position"])
            > (times[b] - times[split]) * SPEED
        ):
            continue
        left = states[a]
        start = [(times[a], left["position"], left["observation_ids"][0], uid, 1)]
        start.append((times[split], *start[0][1:]))
        end = [
            (times[i], q["position"], q["observation_ids"][0], q["player_uid"], 1)
            for i, q in [(split, peer), (b, states[b])]
        ]
        seq = list(samples(times, a + 1, split, start)) + list(
            samples(times, split, b, end)
        )
        return seq, split, dict(portal=name, peers=sorted(arrivals))


def repair_discontinuities(raw, route, source):
    """Move a stale prior boundary or split a false continuous return, never claim a cast."""
    if raw.get("minimap_team_uid") is not None:
        return []
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    lookup = {t: i for i, t in enumerate(times)}
    if times != [f["video_ms"] for f in raw["frames"]] or any(
        s >= t for s, t in pairwise(times)
    ):
        raise ValueError("Unmatched native frames")
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    bind = (source or {}).get("registration", {}).get(
        "overview_sha256"
    ) == BIND_OVERVIEW
    agents = {p["player_uid"]: p["agent"] for p in route["roster"]}
    obs = {o["video_ms"]: o for o in raw["observations"]}
    if len(obs) != len(raw["observations"]) or any(t not in lookup for t in obs):
        raise ValueError("Unmatched detector ticks")
    barriers = set(movement_boundaries(raw, times, lookup, teams))
    audit = []
    surface = None
    for slot, player in enumerate(frames[0]["players"]):
        uid = player["player_uid"]
        agent = agents[uid]
        if not bind and agent not in ("omen", "phoenix"):
            continue
        states = [f["players"][slot] for f in frames]
        anchors = [i for i, p in enumerate(states) if p.get("observation_ids")]
        for a, b in pairwise(anchors):
            left, right = states[a], states[b]
            if (
                b <= a + 1
                or not 900 <= times[b] - times[a] <= 5000
                or any(
                    p.get("method") != "v2_track_assignment" or not p.get("position")
                    for p in (left, right)
                )
            ):
                continue
            distance = dist(left["position"], right["position"])
            if distance < 18:
                continue
            portal = bind and distance > 50 and not right.get("break_before")
            if not portal and (
                agent not in ("omen", "phoenix")
                or not all(_named(p) for p in (left, right))
            ):
                continue
            backward = not portal and agent == "omen"
            method = "v2_last_or_next_location" if backward else "v2_bracket"
            if bool(right.get("break_before")) != backward or any(
                p.get("method") != method
                or p.get("break_before")
                or not p.get("position")
                or p.get("identity_status") != "ambiguous"
                for p in states[a + 1 : b]
            ):
                continue
            if backward and any(
                dist(p["position"], left["position"]) > 1 for p in states[a + 1 : b]
            ):
                continue
            rec = dict(
                kind="discontinuity",
                uid=uid,
                start=times[a],
                end=times[b],
                status="boundary",
            )
            audit.append(rec)
            if any(
                not valid_minimap_frame(frames[k])
                or not valid_minimap_frame(raw["frames"][k])
                or (uid, times[k]) in barriers
                or (k > a and times[k] - times[k - 1] > 180)
                or states[k]["player_uid"] != uid
                or states[k]["life_state"] != "alive"
                or states[k].get("life_segment_id") != left.get("life_segment_id")
                or any(
                    states[k].get(key)
                    for key in (
                        "identity_conflict",
                        "camera_gap_estimate",
                        "position_region",
                        "verified_displacement",
                        "verified_life_return",
                    )
                )
                for k in range(a, b + 1)
            ):
                continue
            ticks = [o for t, o in obs.items() if times[a] <= t <= times[b]]
            if not ticks or any(
                not valid_minimap_frame(o) or o.get("cut") for o in ticks
            ):
                continue
            rec["status"] = "unsupported"
            if portal:
                candidate = _portal(frames, times, states, teams, a, b)
                if not candidate:
                    continue
                seq, split, details = candidate
                start = a + 1
                rec.update(details)
            else:
                indices = range(b, a, -1) if backward else range(a, b)
                path = _trace(frames, states, obs, times, indices, uid, teams)
                if not path:
                    continue
                if backward:
                    start = lookup[path[0][0]]
                else:
                    # The old portrait must persist until immediately before the new anchor.
                    if (
                        times[b] - path[-1][0] > 150
                        or dist(path[-1][1], right["position"]) < 18
                    ):
                        continue
                    start = a + 1
                    path.append((times[b], *path[-1][1:]))
                seq = list(samples(times, start, b, path))
                split = start if backward else b
            if (
                max(
                    dist(xy, states[k]["position"])
                    for k, (xy, _, _) in enumerate(seq, start)
                )
                < 10
            ):
                continue
            surface = surface or registered_artwork(source)
            if not surface or any(
                not all(0 <= x <= 100 for x in xy) or surface.distance_at(xy) > 1.5
                for xy, _, _ in seq
            ):
                rec["status"] = "off_map"
                continue
            for k, (xy, ids, owners) in enumerate(seq, start):
                p = states[k]
                p.update(
                    position=xy,
                    method="visual_discontinuity",
                    position_source="interpolated",
                    identity_status="ambiguous",
                    identity_candidates=sorted({uid} | owners),
                    observation_ids=[],
                    support_ids=list(dict.fromkeys(ids)),
                    break_before=k == split,
                    uncertainty=dict(
                        radius_percent=max(
                            3, p.get("uncertainty", {}).get("radius_percent", 0)
                        )
                    ),
                )
            right["break_before"] = split == b
            rec.update(
                status="applied",
                frames=len(seq),
                break_ms=times[split],
                replaced_direct=0,
            )
    return audit
