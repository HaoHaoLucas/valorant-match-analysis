"""Withhold native time intervals and compare fixed, retimed and velocity-conditioned bridges."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import math
from pathlib import Path

from . import trajectory_route_appearance as visual
from . import trajectory_route_camera_gap as camera
from . import trajectory_route_bridge_motion as motion
from . import trajectory_route_surface
from .store import atomic_json
from .trajectory_reconstruction import map_image, read, sha
from .trajectory_route_benchmark import metrics
from .trajectory_route_prior import RoutePrior


def _tracks(frames):
    observations, barriers = defaultdict(list), defaultdict(list)
    previous_life = {}
    for frame in frames:
        t = frame["video_ms"]
        registered = visual.valid(frame)
        for state in frame["players"]:
            uid = state["player_uid"]
            life = state.get("life_segment_id")
            changed_life = (
                life and previous_life.get(uid) and previous_life[uid] != life
            )
            if (
                not registered
                or changed_life
                or state["life_state"] == "dead"
                or state.get("verified_displacement")
            ):
                barriers[uid].append(t)
            if life:
                previous_life[uid] = life
            if registered and visual.named_root(state):
                observations[uid].append((t, state["position"]))
    return observations, barriers


def _case(t, lo, hi, left, right, surface, prior):
    a = camera._consistent_endpoint(left, lo, True)
    b = camera._consistent_endpoint(right, hi, False)
    path = camera._curve(a, b, surface)
    if path is None:
        return None
    duration = b["video_ms"] - a["video_ms"]
    vertices, arc = path
    historical = None
    if prior and arc[-1] > 0:
        historical = prior.shape(vertices, arc / arc[-1], duration, surface)
        if historical:
            path = historical[:2]
    baseline = camera._estimate(t, a, b, path)[0]
    rates = motion.edge(left, a, True), motion.edge(right, b, False)
    timed = motion.retime(path, duration, *rates)
    result = motion.refine(path, duration, *rates, surface)
    pace_only = camera._estimate(t, a, b, timed[0])[0] if timed else baseline
    prediction = camera._estimate(t, a, b, result[0])[0] if result else baseline
    return (
        baseline,
        pace_only,
        prediction,
        result[1]["kind"] if result else None,
        bool(historical),
    )


def evaluate(bundle, references, spans, surface=None, prior=None):
    frames = bundle["frames"]
    rid = frames[0]["round_uid"]
    if any(f["round_uid"] != rid for f in frames):
        raise ValueError("Select a single native round before masking")
    times = {f["video_ms"] for f in frames}
    available, barriers = _tracks(frames)
    timestamps = {uid: [t for t, _ in rows] for uid, rows in available.items()}
    seen = set()
    cases = []
    for ref in references:
        if (
            ref["round_uid"] != rid
            or not ref.get("visible")
            or not ref.get("position_evaluable")
            or ref.get("position") is None
        ):
            continue
        t, uid = ref["video_ms"], ref["player_uid"]
        if t not in times or (uid, t) in seen:
            raise ValueError("Reference requires a unique player and native timestamp")
        seen.add((uid, t))
        mask_id = hashlib.sha256(f"{rid}|{t}|{uid}".encode()).digest()
        fraction = (0.25, 0.5, 0.75)[mask_id[0] % 3]
        rows = available[uid]
        pts = timestamps.get(uid, [])
        limits = barriers[uid]
        i = bisect_left(limits, t)
        if i < len(limits) and limits[i] == t:
            continue
        first = bisect_right(pts, limits[i - 1]) if i else 0
        last = bisect_left(pts, limits[i]) if i < len(limits) else len(rows)
        for span in spans:
            lo = t - span * fraction
            hi = lo + span
            left = rows[
                max(first, bisect_left(pts, lo - 2200)) : min(
                    last, bisect_left(pts, lo)
                )
            ]
            right = rows[
                max(first, bisect_right(pts, hi)) : min(
                    last, bisect_right(pts, hi + 2200)
                )
            ]
            result = _case(t, lo, hi, left, right, surface, prior)
            if result:
                old, timed, new, kind, historical = result
                cases.append(
                    dict(
                        t=t,
                        uid=uid,
                        span=span,
                        fraction=fraction,
                        fitted=kind is not None,
                        motion_model=kind,
                        historical=historical,
                        before=math.dist(old, ref["position"]),
                        pace_only=math.dist(timed, ref["position"]),
                        after=math.dist(new, ref["position"]),
                    )
                )
    summary = {}
    for span in spans:
        subset = [q for q in cases if q["span"] == span]
        summary[str(span)] = dict(
            requested=len(seen),
            changed=sum(q["fitted"] for q in subset),
            **{
                key: metrics([q[key] for q in subset])
                for key in ("before", "pace_only", "after")
            },
        )
    return dict(rid=rid, reference_centers=len(seen), summary=summary, cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reconstruction", "config", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--route-prior", type=Path)
    parser.add_argument("--mask-ms", type=int, nargs="+", default=[3000, 7000, 10000])
    args = parser.parse_args(argv)
    if min(args.mask_ms) <= 0 or len(set(args.mask_ms)) != len(args.mask_ms):
        parser.error("Choose distinct positive mask lengths")
    bundle = read(args.reconstruction)
    source = read(args.config)["sources"][bundle["map_uid"]]
    prior = None
    if args.route_prior:
        image = map_image(source)
        if image is None:
            raise ValueError("A route prior requires a registered overview")
        prior = RoutePrior(args.route_prior, image.stem.lower(), bundle["map_uid"])
    report = evaluate(
        bundle,
        read(args.references),
        args.mask_ms,
        trajectory_route_surface.registered_artwork(source),
        prior,
    )
    report["inputs_sha256"] = {
        key: sha(getattr(args, key))
        for key in ("reconstruction", "config", "references")
    }
    if prior:
        report["historical_route_prior"] = prior.provenance
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
