"""Keep unbound, color-labelled mirror tracks separate from named measurements."""

import math
from collections import defaultdict

from .trajectory_route_appearance import valid
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED


def mirror_candidates(raw, routes):
    frames = routes["frames"]
    lookup = {f["video_ms"]: i for i, f in enumerate(frames)}
    previous = {}
    count = 0
    for ob in raw["observations"]:
        i = lookup[ob["video_ms"]]
        groups = defaultdict(list)
        for det in ob["detections"]:
            h = det.get("mirror_candidate")
            if h:
                groups[h["color"], h["agent"]].append(det)
        current = {}
        for key, boxes in groups.items():
            if len(boxes) != 1 or not valid(frames[i]):
                continue
            det = boxes[0]
            h = det["mirror_candidate"]
            old = previous.get(key)
            track = det["detection_id"]
            start = i
            if old:
                a, last, old_track = old
                dt = ob["video_ms"] - frames[a]["video_ms"]
                if (
                    0 < dt <= MAX_SAMPLE_GAP
                    and math.dist(det["center_plot"], last["center_plot"])
                    <= 2 + dt * SPEED
                    and all(
                        valid(f)
                        and not f.get("validity", {}).get("broadcast_replay")
                        and all(
                            p["life_state"] != "dead"
                            and not p.get("verified_displacement")
                            and not p.get("identity_conflict")
                            for p in f["players"]
                            if p["player_uid"] in h["uids"]
                        )
                        for f in frames[a : i + 1]
                    )
                ):
                    start, track = a + 1, old_track
            for j in range(start, i + 1):
                f = frames[j]
                if f.get("validity", {}).get("broadcast_replay"):
                    continue
                candidates = [
                    p
                    for p in f["players"]
                    if p["player_uid"] in h["uids"]
                    and p["life_state"] != "dead"
                    and not p.get("identity_conflict")
                    and p.get("method") != "awaiting_visual_return"
                ]
                if not candidates:
                    continue
                xy = det["center_plot"]
                ids = [det["detection_id"]]
                if j < i:
                    frac = (f["video_ms"] - frames[a]["video_ms"]) / dt
                    xy = [x + frac * (y - x) for x, y in zip(last["center_plot"], xy)]
                    ids.insert(0, last["detection_id"])
                uids = [p["player_uid"] for p in candidates]
                state = dict(
                    track_id=track,
                    position=xy,
                    identity_status="ambiguous",
                    identity_candidates=uids,
                    color=key[0],
                    agent=key[1],
                    position_source="observed" if j == i else "interpolated",
                    evidence_ids=ids,
                )
                f.setdefault("unbound_tracks", []).append(state)
                for p in candidates:
                    if p.get("position") is None:
                        p.update(identity_status="ambiguous", identity_candidates=uids)
                        p.setdefault("position_candidates", []).append(
                            dict(track_id=track, position=xy)
                        )
                count += 1
            current[key] = i, det, track
        previous = current
    return count
