"""Verify otherwise unexplained player relocations from native minimap portraits."""

from collections import defaultdict
from bisect import bisect_left
import math

from .trajectory_route_appearance import valid
from .trajectory_route_displacements import _native_change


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
            if (
                teams.get(u) is None
                or d.get("shared_uids")
                or d.get("visual_team_uid") != teams[u]
                or d["visual_identity_scores"][u] < 0.95
                or d.get("detector_score", 0) < 0.8
                or any(
                    v >= 0.45
                    for rival, v in d["visual_identity_scores"].items()
                    if rival != u
                )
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


def portrait_relocations(raw, source, existing):
    frames = raw["frames"]
    if not raw.get("observations") or not source.get("registration", {}).get(
        "homography"
    ):
        return []
    times = [f["video_ms"] for f in frames]
    found = []
    observations = {o["video_ms"]: o for o in raw["observations"]}
    nodes, contested = _runs(raw)
    for uid, runs in nodes.items():
        for old, new in zip(runs, runs[1:]):
            a, b = old[-1], new[0]
            if (
                not 0 < b[0] - a[0] <= 300
                or math.dist(a[1], b[1]) < 12
                or min(len(old), len(new)) < 4
                or a[0] - old[0][0] < 500
                or new[-1][0] - b[0] < 500
                or any(
                    e["player_uid"] == uid and a[0] - 300 <= e["video_ms"] <= b[0] + 300
                    for e in existing
                )
            ):
                continue
            # A pile of portraits at a spawn or collision cannot certify an
            # individual arrival, even with a confident face classification.
            boxes = observations[b[0]]["detections"]
            face = next(d for d in boxes if d["detection_id"] == b[2])
            if any(
                d is not face
                and math.dist(face["center_px"], d["center_px"])
                <= 1.5 * source["avatar_diameter_px"]
                for d in boxes
            ):
                continue
            lo, hi = bisect_left(times, a[0]), bisect_left(times, b[0])
            pre = next(s for s in reversed(old) if a[0] - s[0] >= 500)
            post = next(s for s in new if s[0] - b[0] >= 500)
            if any(pre[0] <= t <= post[0] for t in contested[uid]):
                continue
            pre_i, post_i = bisect_left(times, pre[0]), bisect_left(times, post[0])
            bracket = frames[pre_i : post_i + 1]
            states = [
                next(p for p in f["players"] if p["player_uid"] == uid) for f in bracket
            ]
            if (
                any(
                    not valid(f) or f.get("validity", {}).get("broadcast_replay")
                    for f in bracket
                )
                or any(
                    y["video_ms"] - x["video_ms"] > 150
                    for x, y in zip(bracket, bracket[1:])
                )
                or any(p["life_state"] == "dead" for p in states)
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
            found.append(
                dict(
                    kind="visual_relocation",
                    source="sustained_native_portrait_switch",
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
    return found
