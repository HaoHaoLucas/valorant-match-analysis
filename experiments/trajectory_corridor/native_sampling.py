"""Offline sampling ablations on one fixed, pre-recovery observer round.

Only the original 15 Hz observations can trigger denser sampling. The extra
frames are measured independently and merged by exact native PTS afterwards.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import math

from src.vod_enrichment import trajectory_upstream as upstream
from src.vod_enrichment.trajectory_native_evidence import _measurements


def _timeline(control, source):
    provenance = control["provenance"]
    inputs = provenance["upstream"]
    if (
        inputs.get("method") != "visual_evidence"
        or inputs.get("fps") != 15
        or inputs.get("old_positions_used") is not False
        or provenance.get("matched_replay_positions_used") is not False
        or source["map_id"] != control["map_uid"]
        or source["media_sha256"] != provenance["media_sha256"]
        or "killfeed_evidence" in control
        or "visual_relocations" in control
    ):
        raise ValueError("Expected a pre-recovery, video-only 15 Hz observer control")
    # native_timeline drops any original frame assignments. Isolate the new
    # frame dictionaries before calling it, leaving the original data untouched.
    empty = dict(control, frames=[dict(frame) for frame in control["frames"]])
    return upstream.native_timeline(empty, source, control["hud_mapping"])


def _check_sample(observation, frame, segment, rect):
    if (
        observation["round_uid"] != frame["round_uid"]
        or observation["video_ms"] != frame["video_ms"]
        or observation["view_valid"] is not upstream.valid(frame)
        or observation["segment_id"] != segment
        or observation["roi_px"] != rect
        or observation.get("cut", False) != frame["validity"].get("cut", False)
        or (not observation["view_valid"] and observation["detections"])
    ):
        raise ValueError("Mismatched native sample, life segment, view or registration")
    prefix = f"{frame['round_uid']}:{frame['video_ms']:.6f}:"
    for i, det in enumerate(observation["detections"]):
        if (
            det["detection_id"] != prefix + str(i)
            or not math.isfinite(det["detector_score"])
            or len(det["center_px"]) != 2
            or not all(map(math.isfinite, det["center_px"]))
        ):
            raise ValueError(
                "Only original per-frame detector measurements are eligible"
            )


def _top(scores):
    """Absolute roster mass. Never renormalize weak evidence across the roster."""
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
        raise ValueError("Expected finite visual identity scores in [0, 1]")
    order = sorted(scores, key=scores.get, reverse=True)
    if not order:
        return None, False
    first = scores[order[0]]
    second = scores[order[1]] if len(order) > 1 else 0
    split_vote = second >= 0.25 and first - second <= 0.2
    return (order[0] if first > 0.5 and first > second else None), split_vote


def _changed_vote(previous, current, radius):
    """Check for a high-confidence identity change at mutually nearest centers."""
    if not previous or not current:
        return False

    def nearest(point, candidates):
        distances = [math.dist(point, xy) for xy, _ in candidates]
        distance = min(distances)
        if distance <= radius and distances.count(distance) == 1:
            return distances.index(distance)
        return None

    for i, (point, uid) in enumerate(current):
        if uid is None:
            continue
        j = nearest(point, previous)
        if j is not None:
            other, old = previous[j]
            if old and uid != old and nearest(other, current) == i:
                return True
    return False


def schedule(control, source, *, context_ms=200.0):
    """Return actual sampled timestamps, including empty invalid-view slots.

    A is the production cadence. B keeps every native slot. C adds valid
    neighbors of overlapping icons. D adds valid neighbors of conflicting
    identity votes. Both adaptive arms use offline context on either side of
    each trigger, bounded by the original native segments.
    """
    diameter = source["avatar_diameter_px"]
    if (
        not math.isfinite(diameter)
        or diameter <= 0
        or not math.isfinite(context_ms)
        or context_ms < 0
    ):
        raise ValueError("Invalid portrait diameter or sampling context")
    native = _timeline(control, source)
    all_pts = [f["video_ms"] for f, _ in native.values()]
    original = list(upstream.sample_times(native, 15))
    if [o["video_ms"] for o in control["observations"]] != original:
        raise ValueError("Control observations differ from the native 15 Hz grid")
    segments = defaultdict(list)
    for frame, segment in native.values():
        if upstream.valid(frame):
            segments[segment].append(frame["video_ms"])

    selected = {"C": set(original), "D": set(original)}
    triggers = []
    previous = []
    previous_segment = None
    for obs in control["observations"]:
        t = obs["video_ms"]
        frame, segment = native[round(t, 3)]
        _check_sample(obs, frame, segment, source["registration"]["rect"])
        if not obs["view_valid"]:
            continue
        current = []
        reasons = []
        for d in obs["detections"]:
            uid, split = _top(d["visual_identity_scores"])
            current.append((d["center_px"], uid))
            if split and "split_vote" not in reasons:
                reasons.append("split_vote")
        winners = [uid for _, uid in current if uid is not None]
        if len(set(winners)) < len(winners):
            reasons.append("duplicate_vote")
        if previous_segment == segment and _changed_vote(
            previous, current, 0.5 * diameter
        ):
            reasons.append("changed_vote")
        previous, previous_segment = current, segment
        overlap = any(
            math.dist(a, b) < 0.75 * diameter
            for (a, _), (b, _) in combinations(current, 2)
        )
        if overlap or reasons:
            pts = segments[segment]
            start = bisect_left(pts, t - context_ms)
            stop = bisect_right(pts, t + context_ms)
            if overlap:
                selected["C"].update(pts[start:stop])
            if reasons:
                selected["D"].update(pts[start:stop])
            triggers.append(
                dict(video_ms=t, segment_id=segment, overlap=overlap, identity=reasons)
            )
    return dict(
        A=original,
        B=all_pts,
        C=sorted(selected["C"]),
        D=sorted(selected["D"]),
        context_ms=context_ms,
        triggers=triggers,
    )


def replay(
    control, source, initial_mapping, models, measured, arm, *, context_ms=200.0
):
    """Return an isolated detector export for the unchanged downstream V2 pass.

    'measured' supplies the valid extra samples with the same unbound fields as
    load_native_evidence(). No frame is decoded or synthesized by this function.
    The final HUD mapping and all original detector records stay fixed.
    """
    if arm not in ("A", "B", "C", "D"):
        raise ValueError("Expected arm A, B, C or D")
    plan = schedule(control, source, context_ms=context_ms)
    output = deepcopy(control)
    if arm == "A":
        return output
    provenance = control["provenance"]
    if (
        sha256(upstream._encoded(initial_mapping)).hexdigest()
        != provenance["upstream"]["mapping_sha256"]
        or models["detector"]["model_sha256"] != provenance["center_sha256"]
        or upstream.portrait_checkpoint(models, source)["checkpoint_sha256"]
        != provenance["agent_sha256"]
        or models["team_color_checkpoint_sha256"] != provenance["color_sha256"]
    ):
        raise ValueError(
            "Control and supplemental measurements require matching models and HUD inputs"
        )
    native = _timeline(output, source)
    wanted = set(plan[arm]) - set(plan["A"])
    observations = {obs["video_ms"]: obs for obs in output["observations"]}
    extra = {}
    for row in measured:
        t = row["video_ms"]
        if t not in wanted:
            continue
        frame, segment = native[round(t, 3)]
        _check_sample(row, frame, segment, source["registration"]["rect"])
        if not row["view_valid"] or t in extra:
            raise ValueError("Duplicate or invalid extra sample")
        for det in row["detections"]:
            if (
                det["portrait"]["checkpoint_sha256"] != provenance["agent_sha256"]
                or det["team_color"]["checkpoint_sha256"] != provenance["color_sha256"]
                or det["geometry"]["avatar_diameter_px"] != source["avatar_diameter_px"]
                or list(upstream.transform(det["center_px"], source["registration"]))
                != det["center_plot"]
            ):
                raise ValueError(
                    "Supplemental measurement differs from frozen models or projection"
                )
        extra[t] = deepcopy(row)

    valid_rows = []
    frame_index = {frame["video_ms"]: i for i, frame in enumerate(output["frames"])}
    for t in sorted(wanted):
        frame, segment = native[round(t, 3)]
        if upstream.valid(frame):
            if t not in extra:
                raise ValueError("Missing measured native sample")
            observations[t] = extra[t]
            valid_rows.append(extra[t])
        else:
            observations[t] = dict(
                video_ms=t,
                round_uid=frame["round_uid"],
                view_valid=False,
                cut=frame["validity"].get("cut", False),
                roi_px=list(source["registration"]["rect"]),
                segment_id=segment,
                detections=[],
            )
        output["frames"][frame_index[t]] = frame

    evidence, names = {}, {}
    for start in range(0, len(valid_rows), 8):
        batch = valid_rows[start : start + 8]
        scores, bindings = upstream._bind_measurements(
            batch,
            _measurements(batch, native, initial_mapping),
            source,
            models.get("identity_policy"),
            True,
            True,
        )
        evidence.update(scores)
        names.update(bindings)
    upstream._finish_round(
        output,
        valid_rows,
        native,
        source,
        output["hud_mapping"],
        models,
        names,
        evidence,
        False,
        True,
        True,
    )
    output["observations"] = [observations[t] for t in plan[arm]]
    provenance = output["provenance"]["upstream"]
    provenance["fps"] = None
    provenance["sampling"] = dict(
        arm=arm,
        baseline_hz=15,
        context_ms=context_ms,
        extra_valid=len(valid_rows),
        extra_invalid=len(wanted) - len(valid_rows),
        frozen_hud_mapping=True,
    )
    return output
