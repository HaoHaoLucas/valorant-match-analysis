"""Measure a single-sided camera estimate against held-out positions in native video."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
from pathlib import Path

from . import trajectory_route_appearance as visual
from . import trajectory_route_camera_gap as camera
from . import trajectory_route_camera_peers as peers
from . import trajectory_route_surface
from .store import atomic_json
from .trajectory_reconstruction import read, sha
from .trajectory_route_benchmark import metrics


def _side(votes, times, uid, boundary, before):
    lo, hi = (boundary - 2200, boundary) if before else (boundary, boundary + 2200)
    pts = times.get(uid, [])
    return votes[uid][bisect_right(pts, lo) : bisect_left(pts, hi)]


def _peer_fit(votes, times, uids, left, right, anchor, before, diameter, surface):
    pairs = {}
    for uid in uids:
        a = camera._consistent_endpoint(
            _side(votes, times, uid, left, True), left, True
        )
        b = camera._consistent_endpoint(
            _side(votes, times, uid, right, False), right, False
        )
        if a and b and camera._curve(a, b, surface) is not None:
            pairs[uid] = dict(before=a, after=b)
    return peers.fit(anchor, before, pairs, diameter)


def evaluate(bundle, references, horizons, surface, diameter=None):
    frames = bundle["frames"]
    rid = frames[0]["round_uid"]
    if any(f["round_uid"] != rid for f in frames):
        raise ValueError("Select one native round before masking")
    frame_times = {f["video_ms"] for f in frames}
    votes = defaultdict(list)
    for f in frames:
        if visual.valid(f):
            for p in f["players"]:
                if visual.named_root(p):
                    votes[p["player_uid"]].append((f["video_ms"], p["position"]))
    times = {uid: [t for t, _ in seq] for uid, seq in votes.items()}
    teams = {
        p["player_uid"]: p["team_uid"]
        for p in bundle.get("roster", [])
        if p.get("team_uid") is not None
    }
    rows = []
    seen = set()
    for q in references:
        if q["round_uid"] != rid or not (
            q.get("visible")
            and q.get("position_evaluable")
            and q.get("position") is not None
        ):
            continue
        uid, t = q["player_uid"], q["video_ms"]
        if (uid, t) in seen or t not in frame_times:
            raise ValueError("Reference requires a unique player and native timestamp")
        seen.add((uid, t))
        teammates = [
            u for u, team in teams.items() if u != uid and team == teams.get(uid)
        ]
        for horizon in horizons:
            for before in (True, False):
                boundary = t - horizon if before else t + horizon
                side = _side(votes, times, uid, boundary, before)
                anchor = camera._consistent_endpoint(side, boundary, before)
                if anchor is None:
                    continue
                fit = camera._edge_motion(side, anchor, before, surface)
                a, b = (anchor, None) if before else (None, anchor)
                estimate, radius = camera._estimate(t, a, b, None, fit)
                individual = math.dist(estimate, q["position"])
                group = None
                if fit and diameter and len(teammates) >= 2 and horizon < 10000:
                    far = min(horizon, 10000 - horizon)
                    left, right = (boundary, t + far) if before else (t - far, boundary)
                    candidate = _peer_fit(
                        votes,
                        times,
                        teammates,
                        left,
                        right,
                        anchor,
                        before,
                        diameter,
                        surface,
                    )
                    duration = (right if before else left) - anchor["video_ms"]
                    if candidate and peers.feasible(
                        anchor, fit, candidate, duration, surface
                    ):
                        group = candidate
                        dt = t - anchor["video_ms"]
                        estimate = peers.position(anchor, fit, group, dt)
                        radius = min(
                            100.0,
                            2
                            + camera.SPEED * abs(dt)
                            + math.dist(estimate, anchor["position"]),
                        )
                rows.append(
                    dict(
                        player_uid=uid,
                        video_ms=t,
                        horizon_ms=horizon,
                        side="past" if before else "future",
                        anchor_ms=anchor["video_ms"],
                        motion=fit,
                        teammate_motion=group,
                        individual=individual,
                        hold=math.dist(anchor["position"], q["position"]),
                        estimate=math.dist(estimate, q["position"]),
                        radius=radius,
                    )
                )
    summary = {}
    for horizon in horizons:
        subset = [r for r in rows if r["horizon_ms"] == horizon]
        summary[str(horizon)] = dict(
            requested=2 * len(seen),
            evaluable=len(subset),
            moving=sum(r["motion"] is not None for r in subset),
            teammate_supported=sum(bool(r["teammate_motion"]) for r in subset),
            hold=metrics([r["hold"] for r in subset]),
            individual=metrics([r["individual"] for r in subset]),
            estimate=metrics([r["estimate"] for r in subset]),
        )
    return dict(round_uid=rid, reference_centers=len(seen), summary=summary, cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reconstruction", "config", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--horizon-ms", nargs="+", type=int, default=[1500, 3500, 6000])
    args = parser.parse_args(argv)
    if min(args.horizon_ms) <= 0 or len(set(args.horizon_ms)) != len(args.horizon_ms):
        parser.error("Choose distinct positive horizons")
    bundle = read(args.reconstruction)
    # The map image and its registration are fixed before masking. Never use
    # hidden subject locations to choose geometry for an evaluation case.
    source = read(args.config)["sources"][bundle["map_uid"]]
    surface = trajectory_route_surface.registered_artwork(source)
    diameter = peers.map_diameter(source["registration"], source["avatar_diameter_px"])
    report = evaluate(bundle, read(args.references), args.horizon_ms, surface, diameter)
    report["inputs_sha256"] = {
        k: sha(getattr(args, k)) for k in ("reconstruction", "config", "references")
    }
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
