"""Hide a time interval around a reference, using only named observations outside it."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path

from . import trajectory_route_motion_curve as motion
from . import trajectory_route_peer_motion as peers
from .trajectory_reconstruction import read, sha
from .trajectory_route_benchmark import metrics


def _raw_observation(state):
    return (
        state.get("position_source") == "observed"
        and state.get("identity_status") == "assigned"
        and state.get("observation_ids")
        and state.get("position") is not None
    )


def _scores(left, right, t, truth, teammates):
    scores = {}
    if left and right and right[0][0] - left[-1][0] <= 3500:
        a, b = left[-1], right[0]
        fraction = (t - a[0]) / (b[0] - a[0])
        linear = [x + (y - x) * fraction for x, y in zip(a[1:], b[1:])]
        controls = motion.fit(left, right)
        curve = (
            motion.position(a[1:], b[1:], controls, fraction) if controls else linear
        )
        if not all(0 <= v <= 100 for v in curve):
            curve = linear
        scores["bridge"] = [math.dist(linear, truth), math.dist(curve, truth)]
    for key, samples, endpoint in (("past_only", left, -1), ("future_only", right, 0)):
        if not samples or abs(t - samples[endpoint][0]) > 1500:
            continue
        anchor = samples[endpoint]
        model = motion.edge_motion(samples, anchor)
        hold = anchor[1:]
        estimate = hold
        if model is not None:
            velocity, decay_ms = model
            contact = peers.contact(teammates, samples, anchor)
            displacement = contact.displacement(t) if contact else None
            projected = motion.edge_position(
                hold, velocity, decay_ms, t - anchor[0], contact, displacement
            )
            if all(0 <= v <= 100 for v in projected):
                estimate = projected
        scores[key] = [math.dist(hold, truth), math.dist(estimate, truth)]
    return scores


def evaluate(routes, references, durations):
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    indices = {t: i for i, t in enumerate(times)}
    entries = {}
    for r in references:
        if (
            r["round_uid"] == frames[0]["round_uid"]
            and r.get("visible")
            and r.get("position_evaluable")
            and r.get("position") is not None
            and r["video_ms"] in indices
        ):
            key = (r["player_uid"], indices[r["video_ms"]])
            if key in entries:
                raise ValueError(
                    "Duplicate player and timestamp in eligible references"
                )
            entries[key] = r
    columns = {p["player_uid"]: [] for p in routes["roster"]}
    for f in frames:
        for p in f["players"]:
            columns[p["player_uid"]].append(p)
    teammates = peers.team_tracks(frames, routes["roster"], columns)
    output = []
    for uid, states in columns.items():
        # Split on source cuts and life boundaries without consulting any missing
        # subject positions or inferred coordinates inside the artificial hole.
        boundary_states = [dict(p, position=(0.0, 0.0)) for p in states]
        for start, stop in motion._segments(frames, boundary_states):
            samples = [i for i in range(start, stop) if _raw_observation(states[i])]
            sample_times = [times[i] for i in samples]
            for (u, i), r in entries.items():
                if u != uid or not start <= i < stop:
                    continue
                t = times[i]
                for gap in durations:
                    k = bisect_right(sample_times, t - gap / 2) - 1
                    n = bisect_left(sample_times, t + gap / 2)
                    left, right = [], []
                    if k >= 0:
                        a = samples[k]
                        lo = bisect_left(
                            sample_times, times[a] - motion.LOCAL_WINDOW_MS, 0, k
                        )
                        left = motion._samples(times, states, samples[lo:k], a, True)
                    if n < len(samples):
                        b = samples[n]
                        hi = bisect_right(
                            sample_times, times[b] + motion.LOCAL_WINDOW_MS, n + 1
                        )
                        right = motion._samples(
                            times, states, samples[n + 1 : hi], b, False
                        )
                    scores = _scores(left, right, t, r["position"], teammates[uid])
                    if not scores:
                        continue
                    output.append(
                        dict(
                            player_uid=uid,
                            video_ms=t,
                            reference_id=r.get("reference_id"),
                            mask_ms=gap,
                            left_pts=[v[0] for v in left],
                            right_pts=[v[0] for v in right],
                            scores=scores,
                        )
                    )
    return dict(
        reference_count=len(entries),
        requested=len(entries) * len(durations),
        cases=output,
    )


def summarize(cases):
    result = {}
    for kind in ("bridge", "past_only", "future_only"):
        rows = [v["scores"][kind] for v in cases if kind in v["scores"]]
        result[kind] = dict(
            baseline=metrics([v[0] for v in rows]),
            candidate=metrics([v[1] for v in rows]),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument(
        "--mask-ms", type=float, nargs="+", default=[400.0, 800.0, 1600.0, 3200.0]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(not math.isfinite(d) or d <= 0 for d in args.mask_ms) or len(
        set(args.mask_ms)
    ) != len(args.mask_ms):
        parser.error("Mask durations must be unique positive finite numbers")
    result = evaluate(read(args.routes), read(args.references), args.mask_ms)
    result.update(
        summary=summarize(result["cases"]),
        routes_sha256=sha(args.routes),
        references_sha256=sha(args.references),
        mask_ms=args.mask_ms,
        scope="Masked observation geometry; repeated masks of a reference are correlated.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
