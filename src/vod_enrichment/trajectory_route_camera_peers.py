"""Use independently bracketed teammates to condition motion at a single visible edge."""

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from .trajectory_route_appearance import project
from .trajectory_route_motion_curve import project_velocity
from .trajectory_routes import SPEED


@dataclass
class _Peer:
    uid: str
    near: dict
    far: dict
    separation: float
    velocity: np.ndarray


def map_diameter(registration, pixels):
    x, y, w, h = registration["rect"]
    center = (x + w / 2, y + h / 2)
    matrix = registration["homography"]
    origin = project(matrix, center)
    return (
        sum(
            math.dist(origin, project(matrix, (center[0] + dx, center[1] + dy)))
            for dx, dy in ((pixels, 0), (0, pixels))
        )
        / 2
    )


def fit(anchor, before, peers, diameter):
    if diameter <= 0:
        return None
    side, other = ("before", "after") if before else ("after", "before")
    candidates = []
    for uid, record in peers.items():
        a, b = record.get(side), record.get(other)
        if (
            not a
            or not b
            or any(v.get("inherited_method") or v.get("shared_members") for v in (a, b))
        ):
            continue
        if abs(a["video_ms"] - anchor["video_ms"]) > 650:
            continue
        distance = math.dist(anchor["position"], a["position"])
        dt = b["video_ms"] - a["video_ms"]
        if distance > 1.5 * diameter or (dt if before else -dt) <= 0:
            continue
        velocity = (np.array(b["position"]) - a["position"]) / dt
        if np.linalg.norm(velocity) <= SPEED:
            candidates.append(_Peer(uid, a, b, distance, velocity))
    best = None
    for a, b in combinations(candidates, 2):
        spans = [
            math.dist(a.near["position"], b.near["position"]),
            math.dist(a.far["position"], b.far["position"]),
        ]
        # Coincident centers cannot independently certify a moving group.
        if min(spans) < 0.45 * diameter or max(spans) > 2 * diameter:
            continue
        if abs(a.far["video_ms"] - b.far["video_ms"]) > 650:
            continue
        horizon = abs((a.far["video_ms"] + b.far["video_ms"]) / 2 - anchor["video_ms"])
        spread = np.linalg.norm(a.velocity - b.velocity) * horizon
        weight = math.exp(
            -0.5
            * (
                (max(a.separation, b.separation) / diameter) ** 2
                + (spread / (2 * diameter)) ** 2
            )
        )
        if weight >= 0.15 and (best is None or weight > best["weight"]):
            best = dict(
                weight=weight,
                velocity=((a.velocity + b.velocity) / 2).tolist(),
                support=[a.uid, b.uid],
                horizon_ms=horizon,
            )
    return best


def position(anchor, edge, group, dt):
    origin = anchor["position"]
    free = project_velocity(origin, edge["velocity"], dt, edge["decay_ms"])
    elapsed = math.copysign(min(abs(dt), group["horizon_ms"]), dt)
    return [
        (1 - group["weight"]) * v + group["weight"] * (x + s * elapsed)
        for v, x, s in zip(free, origin, group["velocity"])
    ]


def feasible(anchor, edge, group, duration, surface):
    clearance = (
        max(0.75, surface.distance_at(anchor["position"]))
        if surface is not None
        else None
    )
    # Both component velocities are bounded. Test the entire curve at steps
    # of at most half a map unit so a rejected correction never creates a jump.
    steps = math.ceil(abs(duration) * SPEED * 2) + 1
    for t in np.linspace(0.0, duration, steps):
        xy = position(anchor, edge, group, t)
        if not all(0 <= x <= 100 for x in xy) or (
            surface is not None and surface.distance_at(xy) > clearance
        ):
            return False
    return True


def apply(report, frames, roster, source, surface):
    teams = {
        p["player_uid"]: p["team_uid"] for p in roster if p.get("team_uid") is not None
    }
    records = report["players"]
    for uid, record in records.items():
        edge = record.get("edge_motion")
        if not edge or uid not in teams:
            continue
        peers = {
            u: r
            for u, r in records.items()
            if u != uid
            and teams.get(u) == teams[uid]
            and r.get("before")
            and r.get("after")
        }
        if len(peers) < 2:
            continue
        before = record["before"] is not None
        anchor = record["before"] or record["after"]
        group = fit(
            anchor,
            before,
            peers,
            map_diameter(source["registration"], source["avatar_diameter_px"]),
        )
        if not group:
            continue
        cells = [
            (f["video_ms"] - anchor["video_ms"], p["camera_gap_estimate"])
            for f in frames
            for p in f["players"]
            if p["player_uid"] == uid and p.get("camera_gap_estimate")
        ]
        if not cells:
            continue
        duration = max((dt for dt, _ in cells), key=abs)
        if not feasible(anchor, edge, group, duration, surface):
            continue
        record["teammate_motion"] = group
        for dt, estimate in cells:
            xy = position(anchor, edge, group, dt)
            estimate.update(
                position=xy,
                method="camera_gap_teammate_motion",
                radius_percent=min(
                    100.0, 2 + SPEED * abs(dt) + math.dist(xy, anchor["position"])
                ),
            )
