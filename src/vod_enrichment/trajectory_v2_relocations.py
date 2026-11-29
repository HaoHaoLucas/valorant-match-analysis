"""Verify otherwise unexplained player relocations from native minimap portraits."""

from collections import defaultdict
from bisect import bisect_left
import math

from .trajectory_route_appearance import valid
from .trajectory_route_displacements import _casts, _native_change
from .trajectory_teleport import (
    bind_portal,
    competing_portal_switches,
    continuous_speed_limit,
    teleport_agent,
)
from .trajectory_v2 import SPEED


def _runs(raw):
    """Split high-confidence, exclusive same-team detections at gaps or jumps."""
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    nodes = defaultdict(list)
    contested = defaultdict(list)
    for observation in raw["observations"]:
        if not observation["view_valid"] or observation.get("cut"):
            continue
        votes = defaultdict(list)
        for d in observation["detections"]:
            scores = d.get("visual_identity_scores", {})
            for u, score in scores.items():
                if score >= 0.45:
                    votes[u].append(d)
        for u, ds in votes.items():
            if len(ds) != 1:
                contested[u].append(observation["video_ms"])
                continue
            d = ds[0]
            if d.get("shared_uids") or any(
                score >= 0.45 for rival, score in d["visual_identity_scores"].items()
                if rival != u
            ):
                contested[u].append(observation["video_ms"])
                continue
            if (
                teams.get(u) is None
                or d.get("visual_team_uid") != teams[u]
                or d["visual_identity_scores"][u] < 0.95
                or d.get("detector_score", 0) < 0.8
            ):
                continue
            runs = nodes[u]
            t, xy = observation["video_ms"], d["center_plot"]
            if (
                not runs
                or t - runs[-1][-1][0] > 220
                or math.dist(xy, runs[-1][-1][1]) > 2.5
            ):
                runs.append([])
            runs[-1].append((t, xy, d["detection_id"]))
    return nodes, contested


def _local_witnesses(old, new, observations, contested, diameter):
    """Require two exclusive portraits at each site around the switch."""
    if min(len(old), len(new)) < 2:
        return False
    pre, a = old[-2:]
    b, post = new[:2]
    if (
        max(a[0] - pre[0], b[0] - a[0], post[0] - b[0]) > 150
        or max(math.dist(pre[1], a[1]), math.dist(b[1], post[1])) > 1.5
        or any(pre[0] <= t <= post[0] for t in contested)
    ):
        return False
    centers = []
    for t, _, detection_id in (pre, a, b, post):
        boxes = observations[t]["detections"]
        face = next(d for d in boxes if d["detection_id"] == detection_id)
        center = face["center_px"]
        if any(d is not face and math.dist(center, d["center_px"]) <= 1.5 * diameter for d in boxes):
            return False
        centers.append(center)
    return math.dist(centers[1], centers[2]) >= diameter


def portrait_relocations(raw, source, existing, *, defer_portals=False, routes=None):
    frames = raw["frames"]
    if not raw.get("observations") or not source.get("registration", {}).get(
        "homography"
    ):
        return []
    route_frames = routes["frames"] if routes is not None else frames
    times = [f["video_ms"] for f in frames]
    found = []
    observations = {o["video_ms"]: o for o in raw["observations"]}
    nodes, contested = _runs(raw)
    agents = {
        p["player_uid"]: teleport_agent(p.get("agent")) for p in raw["roster"]
    }
    windows = defaultdict(list)
    for uid, ticks, _, _ in _casts(raw.get("route_hud") or [], raw["roster"]):
        windows[uid].append((ticks[1], ticks[2] + 4200))
    for uid, runs in nodes.items():
        for old, new in zip(runs, runs[1:]):
            a, b = old[-1], new[0]
            hint = next((w for w in windows[uid] if w[0] <= a[0] and b[0] <= w[1]), None)
            distance = math.dist(a[1], b[1])
            agent = agents[uid]
            portal = bind_portal(source, a[1], b[1])
            capable = agent is not None or portal is not None
            speed = continuous_speed_limit(SPEED, agent, portal)
            if (
                not 0 < b[0] - a[0] <= 300
                or distance <= 2 + speed * (b[0] - a[0])
                or (distance < 12 and not capable)
                or any(
                    e["player_uid"] == uid and a[0] - 300 <= e["video_ms"] <= b[0] + 300
                    for e in existing
                )
            ):
                continue
            sustained = (distance >= 12 and min(len(old), len(new)) >= 4
                         and a[0] - old[0][0] >= 500 and new[-1][0] - b[0] >= 500)
            if sustained:
                pre = next(s for s in reversed(old) if a[0] - s[0] >= 500)
                post = next(s for s in new if s[0] - b[0] >= 500)
                local = any(pre[0] <= t <= post[0] for t in contested[uid])
            else:
                local = True
            if local:
                # A Yoru clone can compete beyond the four immediate switch frames.
                if not capable or (agent == "yoru" and any(
                    a[0] - 500 <= t <= b[0] + 500 for t in contested[uid]
                )):
                    continue
                if not _local_witnesses(old, new, observations, contested[uid], source["avatar_diameter_px"]):
                    continue
                pre, post = old[-2], new[1]
            else:
                # A pile of portraits cannot certify an individual arrival.
                boxes = observations[b[0]]["detections"]
                face = next(d for d in boxes if d["detection_id"] == b[2])
                if any(d is not face and math.dist(face["center_px"], d["center_px"])
                       <= 1.5 * source["avatar_diameter_px"] for d in boxes):
                    continue
            lo, hi = bisect_left(times, a[0]), bisect_left(times, b[0])
            pre_i, post_i = bisect_left(times, pre[0]), bisect_left(times, post[0])
            validation_start = min(pre_i, bisect_left(times, hint[0])) if hint and local and not sustained else pre_i
            bracket = frames[validation_start : post_i + 1]
            states = [
                next(p for p in f["players"] if p["player_uid"] == uid)
                for f in route_frames[validation_start : post_i + 1]
            ]
            if (
                any(not valid(f) for f in bracket)
                or len({f["round_uid"] for f in bracket}) != 1
                or any(
                    y["video_ms"] - x["video_ms"] > 150
                    for x, y in zip(bracket, bracket[1:])
                )
                or any(p["life_state"] == "dead" or p.get("identity_conflict") for p in states)
                or len(
                    {p["life_segment_id"] for p in states if p.get("life_segment_id")}
                )
                > 1
            ):
                continue
            # Include a second witness for a switch on either sampling edge.
            w_lo, w_hi = max(pre_i, lo - 1), min(post_i, hi + 1)
            measured = _native_change(
                source, frames, w_lo, w_hi, a[1], b[1], same_portrait=True
            )
            if measured is None:
                continue
            i, pixels = measured
            split = i - w_lo
            scores = pixels["native_switch_score_pairs"]
            if (
                not lo < i <= hi
                or min(split, len(scores) - split) < 2
                or pixels["same_portrait_score"] < 0.8
                or min(x - y for x, y in scores[split - 2 : split]) < 0.25
                or min(y - x for x, y in scores[split : split + 2]) < 0.25
            ):
                continue
            if local:
                before = scores[split - 2 : split]
                after = scores[split : split + 2]
                if (
                    distance <= 2 + speed * (times[i] - times[i - 1])
                    or any(x < .75 or y > .45 for x, y in before)
                    or any(y < .75 or x > .45 for x, y in after)
                ):
                    continue
            if hint:
                windows[uid].remove(hint)
            found.append(
                dict(
                    kind="visual_relocation",
                    source="local_native_portrait_switch" if local else "sustained_native_portrait_switch",
                    **({"hud_window_ms": list(hint)} if hint and local else {}),
                    **(
                        {"portal": portal[0],
                         "overview_sha256": source["registration"]["overview_sha256"]}
                        if portal else {}
                    ),
                    verified=True,
                    asset_id=raw["asset_id"],
                    round_uid=frames[i]["round_uid"],
                    player_uid=uid,
                    video_ms=times[i],
                    previous_video_ms=times[i - 1],
                    evidence_id=f"portrait-switch:{uid}:{times[i]:.6f}",
                    observation_ids=[s[2] for s in (pre, a, b, post)],
                    native_evidence=pixels,
                )
            )
    if defer_portals:
        return found
    conflicts = competing_portal_switches(
        found, [e for e in existing if e.get("verified")], times
    )
    return [event for event in found if event["evidence_id"] not in conflicts]
