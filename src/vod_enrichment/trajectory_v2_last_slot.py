"""Reacquire an unmeasured player on a continuous native minimap track."""

import math
from collections import defaultdict
from itertools import groupby

from .trajectory_stage1_video import build_tracklets
from .trajectory_v2_allied_tracks import _native_observations


def native_tracks(raw, diameter_px):
    observations = list(_native_observations(raw))
    tracks = build_tracklets(observations, max_distance_px=diameter_px / 3, max_gap_ms=180)
    by_id = {sample["detection_id"]: i for i, track in enumerate(tracks) for sample in track["samples"]}
    return by_id, {o["video_ms"]: o["detections"] for o in observations}


def confirmed_sequences(segment, frames, slot, transits):
    """Keep each native frame between two detection ticks in the same confirmed life."""
    start = 0
    previous = segment[0][1] - 1
    for j, tick in enumerate(segment):
        i = tick[1]
        for k in range(previous + 1, i + 1):
            frame = frames[k]
            player = frame["players"][slot]
            if (player["life_state"] != "alive" or player["position"] is not None
                    or any(a < frame["video_ms"] < b for a, b in transits)):
                if j > start:
                    yield segment[start:j]
                start = j + (k == i)
        previous = i
    if start < len(segment):
        yield segment[start:]


def last_slot_choices(uid, team, sequence, diameter, native, teammates, decoys):
    """Start from repeated roster deductions and follow only measured, unbranched boxes."""
    by_id, detections = native
    runs = defaultdict(list)
    for j, (time, _, players, boxes, _) in enumerate(sequence):
        player = players[uid]
        if player["life_state"] != "alive" or player.get("position") is not None or uid in decoys:
            continue
        peers = [players[u] for u in teammates if u != uid and players[u]["life_state"] != "dead"]
        if not peers or any(p["position"] is None for p in peers):
            continue
        claims = {did for p in players.values() for did in p.get("observation_ids", ())}
        current = {d["detection_id"]: d for d in detections.get(time, ())}
        free = [d for d in current.values() if d["detection_id"] not in claims
                and d.get("visual_team_uid") in (None, team)]
        owned = [p for p in peers if p["life_state"] == "alive" and p["identity_status"] == "assigned"
                 and p["position_source"] in ("observed", "tracked") and len(p["observation_ids"]) == 1]
        witness_ids = tuple(p["observation_ids"][0] for p in owned)
        fully_accounted = len(set(witness_ids)) == len(peers) and all(
            current.get(did, {}).get("detector_score") is not None
            and current[did].get("visual_team_uid") in (None, team) for did in witness_ids
        )
        for det, owners in boxes[team]:
            did = det["detection_id"]
            if (owners or did not in by_id or det.get("detector_score") is None or det.get("shared_uids")
                    or det.get("mirror_candidate") or uid not in det.get("pov_uids", {uid})):
                continue
            scores = det.get("visual_identity_scores", {})
            leader = max(scores, key=scores.get, default=None)
            if leader not in teammates or leader in decoys or not scores[leader]:
                continue
            xy = det["center_plot"]
            if any(math.dist(p["position"], xy) <= diameter for p in peers):
                continue
            sole = len(free) == 1 and free[0]["detection_id"] == did
            witnesses = witness_ids if sole and fully_accounted and det["detector_score"] >= 0.8 else ()
            can_follow = all(p["position_source"] in ("observed", "tracked") for p in peers)
            runs[by_id[did]].append((j, did, xy, witnesses, can_follow))
    choices = {}
    for track in runs.values():
        for _, consecutive in groupby(enumerate(track), lambda item: item[1][0] - item[0]):
            run = [row for _, row in consecutive]
            seeds = [k for k in range(1, len(run)) if run[k - 1][3] and run[k][3]]
            if not seeds:
                continue
            first, last = seeds[0] - 1, seeds[-1]
            supports = (run[first][1], *run[first][3], run[last][1], *run[last][3])
            while first > 0 and run[first - 1][4]:
                first -= 1
            while last + 1 < len(run) and run[last + 1][4]:
                last += 1
            for j, did, xy, _, _ in run[first:last + 1]:
                choices.setdefault(j, []).append(((did,), xy, set(), supports, diameter))
    return choices
