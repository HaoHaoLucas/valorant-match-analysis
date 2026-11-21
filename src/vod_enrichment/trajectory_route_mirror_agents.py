"""Discard isolated player bindings that follow the opposing copy of the same agent."""

from bisect import bisect_left
from collections import defaultdict
import math

from .trajectory_route_appearance import named_root, valid
from .trajectory_route_portrait_sequences import _epochs


def _opponents(roster):
    by_agent = defaultdict(list)
    for player in roster:
        if player.get("agent") and player.get("team_uid"):
            by_agent[player["agent"]].append(player)
    pairs = {}
    for players in by_agent.values():
        if len(players) == 2 and players[0]["team_uid"] != players[1]["team_uid"]:
            left, right = (p["player_uid"] for p in players)
            pairs[left], pairs[right] = right, left
    return pairs


def reject_isolated_bindings(bundle, source, observations):
    """Keep the detection itself available for unassigned or shared tracking."""
    opponents = _opponents(bundle["roster"])
    diameter = source.get("avatar_diameter_px")
    if not opponents or not diameter or diameter <= 0:
        return bundle, []
    frames = bundle["frames"]
    probes = {
        (o["round_uid"], o["video_ms"]): o
        for o in observations
        if o.get("view_valid") and not o.get("cut")
    }
    times = defaultdict(list)
    centers = {}
    for frame in frames:
        t = frame["video_ms"]
        probe = probes.get((frame["round_uid"], t))
        if not probe or not valid(frame):
            continue
        detections = {
            d["detection_id"]: d
            for d in probe.get("detections", ())
            if d.get("detection_id") and d.get("center_px")
        }
        owners = defaultdict(list)
        for p in frame["players"]:
            for key in p.get("observation_ids", ()):
                owners[key].append(p["player_uid"])
        for p in frame["players"]:
            uid = p["player_uid"]
            if (
                uid not in opponents
                or not named_root(p)
                or len(p["observation_ids"]) != 1
            ):
                continue
            key = p["observation_ids"][0]
            if key in detections and owners[key] == [uid]:
                times[uid].append(t)
                centers[uid, t] = (detections[key], p, probe)

    epochs = _epochs(frames, set(times))
    changes = {}
    for uid, sample_times in times.items():
        rival = opponents[uid]
        rival_times = times.get(rival, ())
        for left, t, right in zip(sample_times, sample_times[1:], sample_times[2:]):
            if max(t - left, right - t) > 2200:
                continue
            old, state, probe = centers[uid, t]
            if (state.get("provenance") or {}).get("human_confirmed"):
                continue
            if any(epochs.get((s, uid)) != epochs[t, uid] for s in (left, right)):
                continue
            before, after = (centers[uid, s][0]["center_px"] for s in (left, right))
            xy = old["center_px"]
            if (
                math.dist(before, after) > 1.5 * diameter
                or min(math.dist(before, xy), math.dist(after, xy)) < 2 * diameter
            ):
                continue
            i = bisect_left(rival_times, t)
            if i < 2 or i + 1 >= len(rival_times) or rival_times[i] == t:
                continue
            witnesses = rival_times[i - 2 : i + 2]
            if (
                max(t - witnesses[1], witnesses[2] - t) > 310
                or max(t - witnesses[0], witnesses[3] - t) > 650
                or (t, rival) not in epochs
            ):
                continue
            if any(
                epochs.get((s, rival)) != epochs[t, rival]
                or math.dist(centers[rival, s][0]["center_px"], xy) > 0.5 * diameter
                for s in witnesses
            ):
                continue
            weight = (t - left) / (right - left)
            nearby = [a + weight * (b - a) for a, b in zip(before, after)]
            # A center near the player's own track can belong to a teammate in a stack.
            # It only supports releasing the suspect seed, never a new named observation.
            alternatives = [
                d
                for d in probe["detections"]
                if d.get("center_px")
                and d.get("detector_score", 0) >= 0.65
                and d.get("detection_id")
                and d["detection_id"] != old["detection_id"]
                and math.dist(nearby, d["center_px"]) < diameter
            ]
            if len(alternatives) == 1:
                changes[t, uid] = dict(
                    video_ms=t,
                    player_uid=uid,
                    opponent_uid=rival,
                    released_id=old["detection_id"],
                    nearby_id=alternatives[0]["detection_id"],
                    witness_ids=[
                        centers[rival, s][0]["detection_id"] for s in witnesses
                    ],
                )
    if not changes:
        return bundle, []
    revised = list(frames)
    affected_times = {t for t, _ in changes}
    for i, frame in enumerate(frames):
        t = frame["video_ms"]
        if t not in affected_times:
            continue
        players = []
        for p in frame["players"]:
            change = changes.get((t, p["player_uid"]))
            if change:
                p = dict(
                    p,
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    observation_ids=[],
                    identity_candidates=[p["player_uid"], change["opponent_uid"]],
                )
            players.append(p)
        revised[i] = dict(frame, players=players)
    return dict(bundle, frames=revised), list(changes.values())
