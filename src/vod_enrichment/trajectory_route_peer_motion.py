"""Independent measurements of nearby teammates used to condition a missing player's motion."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
import math

from .trajectory_route_appearance import valid
from .trajectory_routes import SPEED


class MeasuredTrack:
    def __init__(self, frames, states, contested):
        self.times = []
        self.positions = []
        self.segments = []
        segment = 0
        for i, (frame, state) in enumerate(zip(frames, states)):
            t = frame["video_ms"]
            usable = valid(frame) and state["life_state"] != "dead"
            if (
                not usable
                or state.get("break_before")
                or i
                and (
                    t - frames[i - 1]["video_ms"] > 300
                    or frame["round_uid"] != frames[i - 1]["round_uid"]
                    or state.get("life_segment_id")
                    != states[i - 1].get("life_segment_id")
                )
            ):
                segment += 1
            if not (
                usable
                and state.get("position_source") == "observed"
                and state.get("identity_status") == "assigned"
                and state.get("observation_ids")
                and contested[i].isdisjoint(state["observation_ids"])
                and state.get("position") is not None
            ):
                continue
            if self.times:
                elapsed = t - self.times[-1]
                if (
                    elapsed > 360
                    or math.dist(state["position"], self.positions[-1])
                    > SPEED * elapsed + 1e-8
                ):
                    segment += 1
            self.times.append(t)
            self.positions.append(state["position"])
            self.segments.append(segment)

    def support_times(self, times, segment):
        indices = set()
        for t in times:
            k = bisect_left(self.times, t)
            if k == len(self.times) or self.segments[k] != segment:
                continue
            if self.times[k] != t:
                if k == 0 or self.segments[k - 1] != segment:
                    continue
                indices.add(k - 1)
            indices.add(k)
        return [self.times[j] for j in sorted(indices)]

    def at(self, t):
        k = bisect_left(self.times, t)
        if k < len(self.times) and self.times[k] == t:
            return self.segments[k], self.positions[k]
        if k == 0 or k == len(self.times) or self.segments[k] != self.segments[k - 1]:
            return None
        fraction = (t - self.times[k - 1]) / (self.times[k] - self.times[k - 1])
        return self.segments[k], [
            a + (b - a) * fraction
            for a, b in zip(self.positions[k - 1], self.positions[k])
        ]


def team_tracks(frames, roster, columns):
    contested = []
    for frame in frames:
        counts = Counter(
            oid for p in frame["players"] for oid in set(p.get("observation_ids") or ())
        )
        shared = {
            oid for p in frame["players"] for oid in (p.get("group_evidence_ids") or ())
        }
        shared.update(
            p["shared_observation_id"]
            for p in frame["players"]
            if p.get("shared_observation_id")
        )
        contested.append(shared | {oid for oid, count in counts.items() if count > 1})
    tracks = {
        uid: MeasuredTrack(frames, states, contested) for uid, states in columns.items()
    }
    return {
        p["player_uid"]: {
            q["player_uid"]: tracks[q["player_uid"]]
            for q in roster
            if q["player_uid"] != p["player_uid"]
            and p.get("team_uid") is not None
            and q.get("team_uid") == p["team_uid"]
        }
        for p in roster
    }


@dataclass
class Contact:
    uid: str
    track: MeasuredTrack
    segment: int
    origin: list
    weight: float
    proximity: float

    def displacement(self, t):
        sample = self.track.at(t)
        if sample is None or sample[0] != self.segment:
            return None
        return [p - q for p, q in zip(sample[1], self.origin)]


def contact(peers, samples, anchor):
    best = None
    for uid, track in peers.items():
        at_anchor = track.at(anchor[0])
        if at_anchor is None:
            continue
        segment, origin = at_anchor
        offset = [p - q for p, q in zip(anchor[1:], origin)]
        separation = math.hypot(*offset)
        if separation > 5.0:
            continue
        distances, slips = [], []
        for t, *p in samples:
            measurement = track.at(t)
            if t == anchor[0] or measurement is None or measurement[0] != segment:
                continue
            relative = [x - y for x, y in zip(p, measurement[1])]
            distances.append(math.hypot(*relative))
            slips.append(math.dist(offset, relative))
        if not distances:
            continue
        proximity = math.exp(-0.5 * (separation / 2.6) ** 2)
        typical_distance = sum(distances) / len(distances)
        relative_motion = sum(slips) / len(slips)
        weight = proximity * math.exp(
            -0.5 * ((typical_distance / 4.0) ** 2 + (relative_motion / 1.8) ** 2)
        )
        if best is None or weight > best.weight:
            best = Contact(uid, track, segment, origin, weight, proximity)
    return best
