"""Conservative optional recovery for a false roster-completion marker.

This is an evidence provider and never edits the supplied route, consumes a
reference position, fills a missing state, or assigns a peer's observation.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import combinations, pairwise
from math import dist


from .trajectory_prior_paths import _continuous
from .trajectory_team_paths import (
    valid_point,
    carrier_conflict,
)
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_v2 import SPEED
from .trajectory_slot_evidence import slot_windows
from .trajectory_slot_visual import (
    crop_reader,
    direct_refs,
    native_point,
    old_rims,
    partial_match,
    plot_point,
    templates,
)

ORIGIN = "last-slot-portraits"
METHOD = "occluded_last_slot_estimate"


def _close_peers(f, uid, teams, reg, scale):
    peers = []
    for p in f["players"]:
        u = p["player_uid"]
        if (
            u == uid
            or teams[u] != teams[uid]
            or p.get("life_state") != "alive"
            or p.get("method") not in ("v2_track_assignment", "v2_bracket")
            or p.get("identity_conflict")
            or p.get("verified_displacement")
            or p.get("verified_life_return")
            or p.get("boundary_reason")
            or not valid_point(p.get("position"))
        ):
            continue
        ids = p.get("observation_ids") or p.get("support_ids")
        if ids:
            peers.append((u, native_point(p["position"], reg, scale), ids))
    for left, right in combinations(peers, 2):
        if dist(left[1], right[1]) <= 27:
            yield left, right


def _clear_of_opponents(frame, uid, teams, mirror, point, reg, scale):
    for p in frame["players"]:
        player = p["player_uid"]
        if teams[player] == teams[uid] or p.get("life_state") == "dead":
            continue
        xy = p.get("position")
        if player in mirror and (
            p.get("life_state") != "alive"
            or p.get("identity_conflict")
            or p.get("position_source") not in ("observed", "tracked", "interpolated")
            or not valid_point(xy)
        ):
            return False
        if valid_point(xy) and dist(native_point(xy, reg, scale), point) < 21:
            return False
    return True


def _located_mirror(p, t, team, native):
    """Require direct evidence or a bracket with two independent portrait votes."""
    direct = p.get("method") == "v2_track_assignment"
    if not direct and p.get("method") != "v2_bracket":
        return False
    if p.get("identity_status") == "assigned":
        return True
    uid = p["player_uid"]
    ids = p.get("observation_ids" if direct else "support_ids", ())
    if p.get("identity_candidates") != [uid] or len(ids) != (1 if direct else 2):
        return False
    stamps = []
    for did in ids:
        if did not in native:
            return False
        stamp, detection = native[did]
        votes = detection.get("visual_identity_scores", {})
        if (
            abs(t - stamp) > 200
            or detection.get("visual_team_uid") != team
            or detection.get("detector_score", 0) < 0.75
            or votes.get(uid, 0) < 0.9
            or uid in detection.get("suppressed_uids", ())
            or detection.get("shared_uids")
            or votes[uid] - max((v for u, v in votes.items() if u != uid), default=0)
            < 0.04
            or dist(p["position"], detection["center_plot"])
            > 1 + abs(t - stamp) * SPEED
        ):
            return False
        stamps.append(stamp)
    return stamps == [t] if direct else min(stamps) < t < max(stamps)


def _uncontested(timeline, candidate, pair, mirror, flanks, path, reg):
    """No hidden conflict between two accepted crops, including non-detector frames."""
    fs, times, index, teams, obs, ticks, barriers = timeline
    left, right = flanks
    native = {
        d["detection_id"]: (t, d)
        for t in ticks[
            bisect_left(ticks, left - 200) : bisect_right(ticks, right + 200)
        ]
        for d in obs[t]["detections"]
    }
    uid, scale = candidate.uid, candidate.scale
    if any(u in {uid, *pair} and left <= t <= right for u, t in barriers):
        return False
    segments = {
        p["player_uid"]: p.get("life_segment_id")
        for p in fs[index[left]]["players"]
        if p["player_uid"] in pair
    }
    for i in range(index[left], index[right] + 1):
        frame = fs[i]
        if not _clear_of_opponents(
            frame,
            uid,
            teams,
            mirror,
            native_point(path(times[i]), reg, scale),
            reg,
            scale,
        ):
            return False
        target = native_point(path(times[i]), reg, scale)
        if not any(
            {a[0], b[0]} == set(pair)
            and max(dist(target, a[1]), dist(target, b[1])) <= 21
            for a, b in _close_peers(frame, uid, teams, reg, scale)
        ):
            return False
        for p in frame["players"]:
            u = p["player_uid"]
            if (
                u in mirror
                and p.get("life_state") != "dead"
                and not _located_mirror(p, times[i], teams[u], native)
            ):
                return False
            if u in segments and (
                segments[u] != p.get("life_segment_id")
                or (i > index[left] and p.get("break_before"))
            ):
                return False
    return True


def _validate_track(samples, start, stop, reg, scale, report):
    if not samples:
        return None
    before = [s for s in samples if s["t"] < start]
    inside = [s for s in samples if start <= s["t"] <= stop]
    after = [s for s in samples if s["t"] > stop]
    report["support_counts"] = [len(before), len(inside), len(after)]
    if min(len(before), len(inside), len(after)) < 2:
        return None
    # Select the closest corroborating frames. Require both sides of the
    # disputed run, rather than propagating a single fragile portrait crop.
    left, right = before[-3:], after[:3]

    def anchor(pts):
        # Keep exact input PTS, including when only two witnesses exist.
        mid = pts[len(pts) // 2]
        return mid["t"], plot_point(mid["xy_px"], reg, scale)

    ta, pa = anchor(left)
    tb, pb = anchor(right)
    if (
        tb <= ta
        or start - ta > 500
        or tb - stop > 500
        or dist(pa, pb) > SPEED * (tb - ta)
        or any(b["t"] - a["t"] > 400 for a, b in pairwise(left + inside + right))
    ):
        return None

    def point(t):
        return [a + (b - a) * (t - ta) / (tb - ta) for a, b in zip(pa, pb)]

    if any(
        dist(point(s["t"]), plot_point(s["xy_px"], reg, scale)) > 1.5
        for s in left + inside + right
    ):
        return None
    report.update(flanks_ms=[ta, tb], witnesses=left + inside + right)
    return point


def _estimate(raw, candidate, source, media, read, rec, surface, window):
    timeline = candidate.timeline
    fs, times, index, teams, obs, ticks, barriers = timeline
    a, b = candidate.start, candidate.stop
    states, uid = candidate.states, candidate.uid
    weak, scale = candidate.weak, candidate.scale
    reg = source["registration"]
    rect = reg["rect"]
    diameter = source["avatar_diameter_px"]
    start, stop = times[a], times[b]
    if any(
        list(obs[t].get("roi_px", ())) != list(rect)
        for t in ticks[
            bisect_left(ticks, start - 750) : bisect_right(ticks, stop + 750)
        ]
    ):
        rec["status"] = "moving_crop"
        return []
    # Only spend work on an isolated roster completion. Never replace an
    # independent measurement, even when it points to the same location.
    lo = bisect_left(times, start - 750)
    hi = bisect_right(times, stop + 750) - 1
    while lo < a and states[lo].get("life_state") != "alive":
        lo += 1
    while hi > b and states[hi].get("life_state") != "alive":
        hi -= 1
    if (
        any(
            states[i].get("position") is not None
            for i in range(lo, hi + 1)
            if not a <= i <= b
        )
        or not _continuous(raw, fs, states, times, lo, hi, barriers, obs, ticks)
        or any(
            obs[t].get("pov_nameplate", {}).get("player_uid") == uid
            for t in ticks
            if times[lo] <= t <= times[hi]
        )
    ):
        rec["status"] = "other_evidence_or_boundary"
        return []
    if start - times[0] > 5000 or times[0] < 6200:
        rec["status"] = "opening_only"
        return []
    crops = read(media, [t for t, d in weak], rect, scale)
    rims = old_rims(weak, crops, scale)
    rec["candidate_rims"] = rims
    if not rims or any(max(c) > 5 for c in rims):
        rec["status"] = "portrait_rim_or_no_frame"
        return []
    # The prior seconds must belong to the same buy phase. Reject a clip
    # that may include a different live round, a replay, or a stale crop.
    calibration = [times[0] - 6200 + i * 200 for i in range(30)]
    # Only the current round is exempt. A previous interval can end
    # exactly on this round's first frame and still contain the buy samples.
    _, separator, number = fs[0]["round_uid"].rpartition("-r")
    current = str(int(number)) if separator and number.isdigit() else None

    def touches_calibration(limits):
        begin, end = limits
        return begin <= times[0] and end >= calibration[0] - 8.4

    if any(
        str(key) != current and touches_calibration(limits)
        for key, limits in source.get("intervals", {}).items()
    ):
        rec["status"] = "overlapping_round"
        return []
    if any(
        touches_calibration(limits)
        for intervals in (
            *source.get("broadcast_replay_intervals_ms", {}).values(),
            raw.get("broadcast_replay_intervals_ms", ()),
        )
        for limits in intervals
    ):
        rec["status"] = "broadcast_replay"
        return []
    eligible = {}
    for i in range(lo, hi + 1):
        pairs = list(_close_peers(fs[i], uid, teams, reg, scale))
        if pairs:
            eligible[times[i]] = pairs
    if not eligible:
        rec["status"] = "no_pair"
        return []
    refs = direct_refs(timeline, uid, rect, diameter, times[0], times[0] + 26000)
    if not refs:
        rec["status"] = "insufficient_templates"
        return []
    stamps = (
        set(calibration) | set(eligible) | {t for rr in refs.values() for t, v in rr}
    )
    images = read(media, stamps, rect, scale)
    bank, prior, support = templates(refs, images, calibration, scale, rec)
    if not bank:
        rec["status"] = "no_aligned_templates"
        return []
    rec["calibration_pts_ms"] = [p[0] for p in prior[uid]]
    trails = defaultdict(list)
    agent = next(m["agent"] for m in raw["roster"] if m["player_uid"] == uid)
    mirror = {
        p["player_uid"]
        for p in raw["roster"]
        if p["team_uid"] != teams[uid] and p["agent"].casefold() == agent.casefold()
    }
    for t, pairs in sorted(eligible.items()):
        if t not in images or abs(images[t][0] - t) > 1:
            continue
        for left, right in pairs:
            pair = tuple(sorted((left[0], right[0])))
            result = partial_match(images[t][1], bank, uid, [left[:2], right[:2]])
            if not result:
                continue
            xy = plot_point(result["xy_px"], reg, scale)
            if not valid_point(xy) or surface.distance_at(xy) > 0.75:
                continue
            if dist(xy, states[a]["position"]) < 15:
                continue
            if not _clear_of_opponents(
                fs[index[t]], uid, teams, mirror, result["xy_px"], reg, scale
            ):
                continue
            result.update(
                t=t, frame_pts_ms=images[t][0], peer_ids=list(left[2]) + list(right[2])
            )
            trails[pair].append(result)
    rec["candidate_tracks"] = {",".join(k): len(v) for k, v in trails.items()}
    proposals = []
    for pair, samples in trails.items():
        close = []
        for t, x, y, score, _ in prior[uid]:
            if any(
                abs(t - pt[0]) < 1 and 10 <= dist((x, y), pt[1:3]) <= 27
                for peer in pair
                for pt in prior[peer]
            ):
                close.append((t, x, y, round(score, 3)))
        if len(close) < 3 or close[-1][0] - close[0][0] < 400:
            continue
        if dist(close[-1][1:3], samples[0]["xy_px"]) > 36 or any(
            b[0] - a[0] > 500
            or dist(plot_point(a[1:3], reg, scale), plot_point(b[1:3], reg, scale))
            > 1 + SPEED * (b[0] - a[0])
            for a, b in pairwise(close)
        ):
            continue
        details = dict(peer_uids=list(pair), prior_contacts=close)
        path = _validate_track(samples, start, stop, reg, scale, details)
        rec.setdefault("tracks", []).append(details)
        if not path:
            continue
        if not _uncontested(
            timeline, candidate, pair, mirror, details["flanks_ms"], path, reg
        ):
            details["conflict"] = True
            continue
        ids = list(
            dict.fromkeys(
                [did for s in details["witnesses"] for did in s["peer_ids"]]
                + [support[uid][0], support[uid][-1]]
            )
        )
        changes = []
        for i in range(a, b + 1):
            old = states[i]
            xy = path(times[i])
            if not valid_point(xy) or surface.distance_at(xy) > 0.75:
                break
            state = dict(old)
            retire_measurements(old, state)
            state.update(
                position=xy,
                position_source="interpolated",
                method=METHOD,
                identity_candidates=[uid],
                support_ids=ids,
                uncertainty={
                    "radius_percent": max(
                        4.5, old.get("uncertainty", {}).get("radius_percent", 0)
                    )
                },
                partial_portrait_pts=details["flanks_ms"],
            )
            changes.append(
                dict(
                    player_uid=uid,
                    video_ms=times[i],
                    replacement=state,
                    window_id=window,
                )
            )
        else:
            if changes and not carrier_conflict(raw, uid, changes):
                proposals.append((pair, changes))
    if len(proposals) != 1:
        rec["status"] = "competing_or_unsupported_path"
        return []
    rec["status"] = "proposed"
    rec["selected_peers"] = list(proposals[0][0])
    return proposals[0][1]


def propose_last_slot_paths(
    raw, routes, *, surface, source, media=None, read=crop_reader, _timeline=None
):
    """Return an opt-in alternative group. No write, no fallback to unknown."""
    out = dict(windows=[], proposals=[], considered=0, proposed=0)
    for candidate in slot_windows(raw, routes, surface, source, _timeline):
        times = candidate.timeline[1]
        report = dict(
            player_uid=candidate.uid,
            start_ms=times[candidate.start],
            end_ms=times[candidate.stop],
            status="insufficient_evidence",
        )
        window = len(out["windows"])
        out["windows"].append(report)
        out["proposals"].extend(
            _estimate(raw, candidate, source, media, read, report, surface, window)
        )
    out.update(
        considered=len(out["windows"]),
        proposed=sum(w["status"] == "proposed" for w in out["windows"]),
    )
    return out
