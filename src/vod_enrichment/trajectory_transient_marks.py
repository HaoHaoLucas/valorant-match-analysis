"""Experimental correction of short excursions onto non-portrait marks.

The caller binds the local video to the source digest, just as for slot crops.
A weak colour rim alone never qualifies. A recovered team path is contextual
evidence only and never gives the player a teammate's observation.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import dist
from statistics import median

import cv2
import numpy as np

from .trajectory_mirror_slots import _plain, _trusted
from .trajectory_opening_paths import _sample, _trace
from .trajectory_slot_visual import _patch, _team_masks, crop_reader
from .trajectory_static_marks import _crossings, _visible
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import (
    anchored_measurements,
    carrier_conflict,
    nodes,
    observer_timeline,
    path_is_unique,
    solve,
    valid_point,
)
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED
from .trajectory_visual_trials import transform


ORIGIN = "transient-marks"
METHOD = "transient_mark_bracket"
OPENING = "transient-opening"
OPENING_METHOD = "transient_opening_estimate"
_FIELDS = (
    "observation_ids",
    "identity_support_ids",
    "support_ids",
    "native_neighbor_ids",
)
_REPLACE = {
    "v2_track_assignment",
    "v2_last_or_next_location",
    "v2_bracket",
    "v2_registered_edge_approach",
}
_HOLD = {"expired_observer_prior", "unsupported_identity_prior"}


@dataclass
class _Case:
    timeline: tuple
    slot: int
    states: list
    left: int
    right: int
    group: list
    weak: list
    start: int
    stop: int
    center: list
    radius: float
    diameter: float
    side: int
    opening: bool

    @property
    def uid(self):
        return self.states[self.right]["player_uid"]


def _registered(raw, routes, source, surface):
    if (
        surface is None
        or not source
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
        or not source.get("media_sha256")
        or source["media_sha256"] != raw.get("provenance", {}).get("media_sha256")
        or source["media_sha256"]
        != routes.get("provenance", {}).get("upstream", {}).get("media_sha256")
        or source.get("map_id") != raw.get("map_uid")
        or not raw.get("roster")
        or source.get("roster") != raw["roster"]
        or any(
            not p.get("agent") or p["agent"].casefold() == "yoru" for p in raw["roster"]
        )
    ):
        return False
    reg = source.get("registration") or {}
    rect = reg.get("rect") or ()
    size = reg.get("native_size") or ()
    px = source.get("avatar_diameter_px")
    if (
        not isinstance(px, (float, int))
        or not 14 <= px <= 26
        or px != raw.get("avatar_diameter_px")
        or len(rect) != 4
        or len(size) != 2
        or not all(type(x) is int for x in (*rect, *size))
        or min(rect[:2]) < 0
        or min(rect[2:]) < 4 * px
        or any(rect[i] + rect[2 + i] > size[i] for i in (0, 1))
    ):
        return False
    try:
        matrix = np.asarray(reg.get("homography"), dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(
        matrix.shape == (3, 3)
        and np.isfinite(matrix).all()
        and abs(np.linalg.det(matrix)) > 1e-12
    )


def _side(raw, teams, uid, start, stop):
    """Use one resolved offline HUD mapping. Never infer colours from team names."""
    report = raw.get("hud_mapping") or {}
    rid = raw["frames"][0]["round_uid"]
    if report.get("round_uid") != rid or len(set(teams.values())) != 2:
        return None
    active = [
        r
        for r in report.get("intervals", ())
        if r["start_ms"] <= stop and start <= r["end_ms"]
    ]
    if len(active) != 1:
        return None
    row = active[0]
    if (
        row.get("round_uid") != rid
        or row.get("status") != "resolved"
        or row["start_ms"] > start
        or row["end_ms"] < stop
    ):
        return None
    order = [row.get("mapping", {}).get(c, {}).get("team_uid") for c in ("teal", "red")]
    if set(order) != set(teams.values()):
        return None
    return order.index(teams[uid])


def _references(state, ids):
    return any(ids.intersection(state.get(field, ())) for field in _FIELDS)


def _groups(states, times, opening):
    measured = [
        i
        for i, p in enumerate(states)
        if p.get("position") and p.get("observation_ids")
    ]
    starts = [0] + [
        j
        for j in range(1, len(measured))
        if dist(states[measured[j]]["position"], states[measured[j - 1]]["position"])
        > 15
    ]
    # A run without a subsequent measurement never gets a right anchor.
    for lo, hi in pairwise(starts):
        if (lo == 0) != opening or not 2 <= hi - lo <= 100:
            continue
        g = measured[lo:hi]
        b = measured[hi]
        a = None if opening else measured[lo - 1]
        if (
            times[b] - times[a or 0] > (4500 if opening else 18000)
            or times[g[-1]] - times[g[0]] > 6000
            or any(states[i].get("method") != "v2_track_assignment" for i in g)
            or states[b].get("method") != "v2_track_assignment"
            or (
                a is not None
                and states[a].get("method")
                not in ("v2_track_assignment", "v2_visible_team_group")
            )
        ):
            continue
        center = [median(states[i]["position"][ax] for i in g) for ax in (0, 1)]
        radius = max(dist(states[i]["position"], center) for i in g)
        if radius <= 2.3:
            yield a, b, g, center, radius


def _safe_state(p, life):
    return (
        p.get("life_state") == "alive"
        and p.get("life_segment_id") == life
        and p.get("boundary_reason") in (None, "unsupported_prior_reacquisition")
        and not p.get("provenance", {}).get("human_confirmed")
        and not any(
            p.get(key)
            for key in (
                "verified_displacement",
                "verified_life_return",
                "identity_conflict",
                "position_region",
                "camera_gap_estimate",
                "native_neighbor_ids",
                "position_candidates",
                "rejected_observation_ids",
            )
        )
    )


def _flank(case, edge, step):
    fs, times, _, teams, obs, _, barriers = case.timeline
    states = case.states
    life = states[edge].get("life_segment_id")
    witnesses = []
    for i in range(edge, len(states) if step == 1 else -1, step):
        anchor = states[edge]["position"]
        dt = abs(times[i] - times[edge])
        if (
            dt > 2500
            or not _visible(fs[i])
            or not _safe_state(states[i], life)
            or (case.uid, times[i]) in barriers
            or (i != edge and states[max(i, i - step)].get("break_before"))
        ):
            break
        if times[i] not in obs:
            continue
        tick = obs[times[i]]
        if not _visible(tick):
            break
        if anchored_measurements(case.timeline, i, states[i]) and any(
            _trusted(states[i], d, teams[case.uid])
            and dist(anchor, d["center_plot"]) <= 1 + dt * SPEED
            for d in tick["detections"]
        ):
            witnesses.append(times[i])
    return len(witnesses)


def _cases(raw, source, timeline, surface, opening):
    fs, times, index, teams, obs, ticks, barriers = timeline
    reg = source["registration"]
    rect = reg["rect"]
    diameter = 100 * raw["avatar_diameter_px"] / rect[2]
    if not 0 < diameter <= 8:
        return
    for slot, q in enumerate(fs[0]["players"]):
        uid = q["player_uid"]
        ss = [f["players"][slot] for f in fs]
        for a, b, g, center, radius in _groups(ss, times, opening):
            if not valid_point(center) or surface.distance_at(ss[b]["position"]) > 1.5:
                continue
            if not anchored_measurements(timeline, b, ss[b]):
                continue
            if not opening and not anchored_measurements(
                timeline, a, ss[a], diameter=diameter
            ):
                continue
            side = _side(raw, teams, uid, times[g[0]], times[g[-1]])
            if side is None:
                continue
            weak = []
            for i in g:
                p = ss[i]
                if len(p["observation_ids"]) != 1 or p.get("position_source") not in (
                    "tracked",
                    "observed",
                ):
                    break
                hits = [
                    d
                    for d in obs.get(times[i], {}).get("detections", ())
                    if d["detection_id"] == p["observation_ids"][0]
                ]
                if len(hits) != 1:
                    break
                d = hits[0]
                if (
                    not _plain(d)
                    or d.get("native_portrait_evidence")
                    or uid in d.get("suppressed_uids", ())
                    or not d.get("visual_identity_scores")
                    or not 0 <= d["visual_identity_scores"].get(uid, 0) < 0.95
                    or dist(d["center_plot"], p["position"]) > 0.25
                    or not dist(transform(d["center_px"], reg), d["center_plot"])
                    <= 0.25
                ):
                    break
                weak.append((times[i], d))
            if len(weak) != len(g):
                continue
            ids = {d["detection_id"] for _, d in weak}
            if len(ids) != len(g):
                continue
            if opening:
                # Preserve the entire uncertain prefix and any still-referenced
                # observations. Only revise the stale prior after the last mark.
                a = next(
                    (
                        i
                        for i in range(b)
                        if ss[i].get("life_state") == "alive" and times[i] in obs
                    ),
                    None,
                )
                if (
                    a is None
                    or a > g[-1]
                    or any(p.get("life_state") != "unknown" for p in ss[:a])
                ):
                    continue
                start, stop = g[-1] + 1, b - 1
                if start > stop or any(
                    p.get("method") != "v2_last_or_next_location"
                    or p.get("position_source") != "prior_only"
                    or p.get("observation_ids")
                    or not p.get("support_ids")
                    or not set(p["support_ids"]) <= ids
                    for p in ss[start:b]
                ):
                    continue
            else:
                if surface.distance_at(ss[a]["position"]) > 1.5:
                    continue
                affected = [i for i, p in enumerate(ss) if _references(p, ids)]
                start, stop = affected[0], affected[-1]
                if (
                    not a < start <= stop < b
                    or len(affected) != stop - start + 1
                    or any(
                        p.get("method") not in _REPLACE for p in ss[start : stop + 1]
                    )
                    or any(
                        _references(p, ids)
                        for f in fs
                        for p in f["players"]
                        if p["player_uid"] != uid
                    )
                ):
                    continue
            life = ss[b].get("life_segment_id")
            if any(
                not _visible(fs[i])
                or not _visible(raw["frames"][i])
                or not _safe_state(ss[i], life)
                or (i > a and times[i] - times[i - 1] > 250)
                or (
                    ss[i].get("position") is None
                    and (start <= i <= stop or ss[i].get("method") not in _HOLD)
                )
                or (
                    ss[i].get("position") is not None
                    and ss[i].get("break_before")
                    and i not in (a, start, b)
                )
                for i in range(a, b + 1)
            ) or any(u == uid and times[a] <= t <= times[b] for u, t in barriers):
                continue
            in_view = ticks[
                bisect_left(ticks, times[0 if opening else a]) : bisect_right(
                    ticks, times[b]
                )
            ]
            if (
                not in_view
                or any(
                    not _visible(obs[t])
                    or list(obs[t].get("roi_px", ())) != list(rect)
                    or obs[t].get("pov_nameplate", {}).get("player_uid") == uid
                    for t in in_view
                )
                or ids.intersection(
                    _crossings((obs[t] for t in in_view), center, uid, teams[uid])
                )
            ):
                continue
            yield _Case(
                timeline,
                slot,
                ss,
                a,
                b,
                g,
                weak,
                start,
                stop,
                center,
                radius,
                diameter,
                side,
                opening,
            )


def _persistent(case, rect, rec):
    """Require recurrence while the same player is separately confirmed elsewhere."""
    fs, _, idx, teams, obs, ticks, _ = case.timeline
    near, separate = [], []
    for t in ticks:
        o = obs[t]
        if (
            not _visible(o)
            or not _visible(fs[idx[t]])
            or list(o.get("roi_px", ())) != list(rect)
        ):
            continue
        if not any(
            _plain(d) and dist(d["center_plot"], case.center) <= 0.55
            for d in o["detections"]
        ):
            continue
        near.append(t)
        if any(
            _trusted(case.states[idx[t]], d, teams[case.uid])
            and dist(d["center_plot"], case.center) > 15
            for d in o["detections"]
        ):
            separate.append(t)
    rec.update(
        site_ticks=len(near),
        separate_identity_ticks=len(separate),
        persistent_site=bool(near and near[-1] - near[0] >= 10000),
    )
    return len(near) >= 30 and len(separate) >= 8 and separate[-1] - separate[0] >= 1000


def _opponent(case, roster):
    fs, _, _, teams, _, _, _ = case.timeline
    uid = case.uid
    agent = next(p["agent"] for p in roster if p["player_uid"] == uid)
    peers = [
        p["player_uid"]
        for p in roster
        if p["agent"] == agent and teams[p["player_uid"]] != teams[uid]
    ]
    if len(peers) != 1:
        return False
    enemy = peers[0]
    slot = next(i for i, p in enumerate(fs[0]["players"]) if p["player_uid"] == enemy)
    leads = 0
    for i, (_, d) in zip(case.group, case.weak):
        p = fs[i]["players"][slot]
        if (
            p.get("life_state") != "alive"
            or p.get("identity_conflict")
            or p.get("verified_displacement")
            or p.get("verified_life_return")
            or p.get("position_source")
            not in ("observed", "tracked", "interpolated", "group_shared")
            or not valid_point(p.get("position"))
            or dist(p["position"], d["center_plot"]) > case.diameter
        ):
            return False
        scores = d["visual_identity_scores"]
        best = max(scores.values())
        if any(v == best and u not in (uid, enemy) for u, v in scores.items()):
            return False
        leads += scores.get(enemy, 0) > scores.get(uid, 0)
    return leads >= max(3, len(case.weak) / 3)


def _features(patch, side):
    """Use angular extent as well as pixel count to reject lines and small glyphs."""
    y, x = np.mgrid[-10:11, -10:11]
    radius = np.hypot(y, x)
    inside = radius < 0.32 * 18
    band = ~inside & (radius <= 0.57 * 18)
    sector = ((np.arctan2(x, y) + np.pi) * 4 / np.pi).astype(int) % 8
    masks = _team_masks(patch)

    def arc(mask):
        n = np.bincount(sector[band & mask], minlength=8)
        return int(n.sum()), int((n >= 2).sum())

    b, g, r = cv2.split(patch.astype(np.int16))
    neutral = (r > 165) & (g > 165) & (b > 160) & (np.ptp(patch, axis=2) < 45)
    contrast = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[inside].std())
    return (*arc(masks[side]), *arc(masks[1 - side]), arc(neutral)[1], contrast)


def _appearance(case, crops, scale, surface, roster, rec):
    data = []
    for t, d in case.weak:
        if t not in crops or not abs(t - crops[t][0]) <= 1:
            return None
        patch = _patch(crops[t][1], [v * scale - 0.5 for v in d["center_px"]])
        if patch is None:
            return None
        row = _features(patch, case.side)
        if row[0] >= 35 and row[1] >= 4:
            return None
        data.append(row)
    own, spread, _, opponent, white, contrast = [median(col) for col in zip(*data)]
    rec.update(
        rim_pixels=own,
        rim_sectors=spread,
        white_sectors=white,
        interior_std=round(contrast, 3),
    )
    if own > 20 or spread > 3:
        return None
    # An opposite rim may support a separately tracked mirror. It does
    # not establish a stationary map symbol.
    static = rec["persistent_site"] and not any(
        row[2] >= 35 and row[3] >= 4 for row in data
    )
    if static and surface.distance_at(case.center) > 1 and white >= 5 and contrast < 20:
        return "neutral_ring"
    if case.opening or len(data) < 8:
        return None
    if (
        static
        and case.radius <= 0.5
        and spread <= 2
        and max(d["visual_identity_scores"].get(case.uid, 0) for _, d in case.weak)
        < 0.8
    ):
        return "fixed_icon"
    if (
        all(d.get("visual_team_uid") is None for _, d in case.weak)
        and opponent >= 4
        and median(q[2] - q[0] for q in data) > 0
        and _opponent(case, roster)
    ):
        return "opposing_mirror"
    return None


def _closed_path(case, surface, exclude, rec):
    fs, times, idx, teams, obs, ticks, _ = case.timeline
    ss, uid = case.states, case.uid

    def edge(i):
        return times[i], [(ss[i]["position"], ss[i]["observation_ids"][0], uid, True)]

    layers = [edge(case.left)]
    inside = ticks[
        bisect_right(ticks, times[case.left]) : bisect_left(ticks, times[case.right])
    ]
    scores = {}
    banned = {d["detection_id"] for _, d in case.weak} | exclude
    for t in inside:
        candidates = nodes(obs[t], fs[idx[t]], teams[uid], teams, uid)
        choices = [
            q
            for q in candidates
            if q[2] != uid and q[1] not in banned and surface.distance_at(q[0]) <= 1.5
        ]
        layers.append((t, choices))
        scores.update(
            (d["detection_id"], d.get("detector_score", 0))
            for d in obs[t]["detections"]
        )
    layers.append(edge(case.right))
    path = solve(layers)
    rec.update(ticks=len(layers), hits=len(path))
    if (
        len(path) < max(3, 0.9 * len(layers))
        or any(s[0] - p[0] > MAX_SAMPLE_GAP for p, s in pairwise(path))
        or not path_is_unique(layers, path, case.diameter, uid, obs, teams, inside, rec)
    ):
        return []
    quality = median(scores[row[2]] for row in path[1:-1])
    rec["detector_median"] = quality
    if not quality >= 0.75:
        return []
    result = [(t, xy, [did], 1) for t, xy, did, _, _ in path]
    # A visible group is a centroid. Preserve all of its constituent IDs.
    result[0] = (result[0][0], result[0][1], list(ss[case.left]["observation_ids"]), 1)
    return result


def _opening_path(case, raw, surface, rec):
    fs, times, idx, teams, obs, ticks, _ = case.timeline
    start, end = times[case.left], times[case.right]
    rows = [obs[t] for t in ticks if start <= t < end]
    seq = _trace(rows, end, case.states[case.right], teams, case.uid, surface, fs, idx)
    pts = [row[0] for row in seq]
    if (
        len(pts) < max(3, 0.9 * (1 + len(rows)))
        or pts[0] != start
        or max(q - p for p, q in pairwise(pts)) > 250
        or sum(n >= 2 for _, _, _, n in seq) < 0.65 * len(seq)
    ):
        return []
    evidence, valid = set(), []
    for stamp, v in raw.get("spike_carrier_samples", {}).items():
        t = float(stamp)
        if not v or not start <= t < end:
            continue
        if (
            v.get("player_uid") != case.uid
            or v.get("method") != "named_hud_and_minimap_spike"
            or v.get("video_ms") != t
            or t not in idx
            or t in valid
            or not v.get("hud_badge_score", 0) >= 0.63
            or not v.get("evidence_ids")
            or evidence.intersection(v["evidence_ids"])
            or not valid_point(v.get("center"))
            or not 0 < v.get("radius_percent", 0) <= 8
            or dist(_sample(seq, pts, t)[0], v["center"]) > 5
            or dist(case.center, v["center"]) <= 15
        ):
            return []
        valid.append(t)
        evidence.update(v["evidence_ids"])
    named = set()
    for row in rows:
        t = row["video_ms"]
        xy, _ = _sample(seq, pts, t)
        possible = {
            did
            for pos, did, owner, _ in nodes(
                row, fs[idx[t]], teams[case.uid], teams, case.uid
            )
            if owner is None and dist(pos, xy) <= case.diameter
        }
        for d in row["detections"]:
            if (
                d["detection_id"] in possible
                and _plain(d)
                and d.get("visual_identity_scores", {}).get(case.uid, 0) >= 0.65
                and d["visual_identity_scores"][case.uid]
                > max(
                    (
                        score
                        for uid, score in d["visual_identity_scores"].items()
                        if uid != case.uid
                    ),
                    default=0,
                )
                and d.get("detector_score", 0) >= 0.5
            ):
                named.add(t)
    rec.update(
        ticks=1 + len(rows),
        hits=len(pts),
        carrier_readings=len(valid),
        named_ticks=len(named),
    )
    changed_start = times[case.start]
    relevant = sorted(t for t in valid if t >= changed_start)
    rec["local_badges"] = len(relevant)
    rec["local_named"] = sum(t >= changed_start for t in named)
    if (
        len(named) < 2
        or len(valid) < 8
        or max(valid) - min(valid) < 1000
        or len(relevant) < 2
        or not rec["local_named"]
        or max(v - t for t, v in pairwise([changed_start, *relevant, end])) > 500
    ):
        return []
    return seq


def _changes(case, raw, surface, seq, window):
    if not seq:
        return []
    _, times, _, _, _, _, _ = case.timeline
    pts = [p[0] for p in seq]
    ids = {d["detection_id"] for _, d in case.weak}
    states = case.states
    changes = []
    if pts[0] > times[case.start] or pts[-1] < times[case.stop]:
        return []
    for i in range(case.start, case.stop + 1):
        p = states[i]
        xy, support = _sample(seq, pts, times[i])
        if (
            not valid_point(xy)
            or surface.distance_at(xy) > (0.75 if case.opening else 1.5)
            or not support
            or ids.intersection(support)
            or not valid_point(p.get("position"))
        ):
            return []
        new = dict(p)
        retire_measurements(p, new)
        new.update(
            position=xy,
            method=OPENING_METHOD if case.opening else METHOD,
            position_source="extrapolated" if case.opening else "interpolated",
            support_ids=support,
            identity_candidates=[case.uid],
            uncertainty={"radius_percent": 6.0},
        )
        if case.opening and i == case.start:
            new["break_before"] = True
        if not new.get("break_before"):
            prev = changes[-1]["replacement"] if changes else states[i - 1]
            if (
                not prev.get("position")
                or dist(prev["position"], xy) > SPEED * (times[i] - times[i - 1]) + 1e-6
            ):
                return []
        changes.append(
            dict(
                video_ms=times[i],
                player_uid=case.uid,
                window_id=window,
                replacement=new,
            )
        )
    last = case.stop
    following = states[last + 1]
    if (
        not following.get("break_before")
        and following.get("position")
        and dist(following["position"], changes[-1]["replacement"]["position"])
        > SPEED * (times[last + 1] - times[last]) + 1e-6
    ):
        return []
    return [] if carrier_conflict(raw, case.uid, changes) else changes


def _used(changes):
    return {oid for x in changes for oid in x["replacement"]["support_ids"]}


def _distinct(plans, reports, raw, surface):
    """Reroute only isolated pairs with exactly one feasible, nearby alternative.

    A disjoint assignment must survive the same coverage, uniqueness and
    continuity checks as the original. The decision layer still checks every
    provider for shared, conflicting or retired evidence.
    """
    used = {k: _used(changes) for k, (_, changes) in plans.items()}
    pairs = [
        (i, j)
        for i, j in combinations(plans, 2)
        if plans[i][0].uid != plans[j][0].uid and used[i] & used[j]
    ]
    degree = Counter(k for pair in pairs for k in pair)
    rejected = set()
    for i, j in pairs:
        if degree[i] != 1 or degree[j] != 1:
            rejected.update((i, j))
            continue
        options = []
        for chosen, other in ((i, j), (j, i)):
            case, old = plans[chosen]
            if case.opening:
                continue
            detail = {}
            seq = _closed_path(case, surface, used[other], detail)
            new = _changes(case, raw, surface, seq, chosen)
            if not new or any(_used(new) & used[q] for q in plans if q != chosen):
                continue
            deviation = max(
                dist(x["replacement"]["position"], y["replacement"]["position"])
                for x, y in zip(old, new, strict=True)
            )
            if deviation <= case.diameter:
                options.append((chosen, new, detail, deviation))
        if len(options) != 1:
            rejected.update((i, j))
            continue
        k, chosen, detail, deviation = options[0]
        reports[k].update(detail, disjoint_path=True, max_path_change=deviation)
        plans[k] = plans[k][0], chosen
        used[k] = _used(chosen)
    for k in rejected:
        reports[k]["status"] = "competing_support"
        del plans[k]


def _propose(raw, routes, surface, source, media, timeline, opening):
    out = dict(windows=[], proposals=[], considered=0, proposed=0)
    if not media or not _registered(raw, routes, source, surface):
        return out
    timeline = timeline or observer_timeline(raw, routes)
    rect = source["registration"]["rect"]
    scale = 18 / raw["avatar_diameter_px"]
    plans = {}
    for case in _cases(raw, source, timeline, surface, opening):
        times = timeline[1]
        window = len(out["windows"])
        rec = dict(
            player_uid=case.uid,
            start_ms=times[case.start],
            end_ms=times[case.stop],
            center=case.center,
            mark_ticks=len(case.weak),
            status="insufficient_anchor",
        )
        out["windows"].append(rec)
        flank = (
            0 if opening else _flank(case, case.left, -1),
            _flank(case, case.right, 1),
        )
        rec["flank_witnesses"] = list(flank)
        if max(flank) < 2 or not _persistent(case, rect, rec):
            continue
        rec["status"] = "no_visual_contradiction"
        wanted = [t for t, _ in case.weak]
        crops = crop_reader(media, wanted, rect, scale)
        if (
            len(crops) != len(wanted)
            or any(
                t not in crops
                or crops[t][1].shape[:2]
                != (round(rect[3] * scale), round(rect[2] * scale))
                for t in wanted
            )
            or any(crops[t][0] >= crops[u][0] for t, u in pairwise(wanted))
        ):
            continue
        mode = _appearance(case, crops, scale, surface, raw["roster"], rec)
        if not mode:
            continue
        rec.update(status="insufficient_path", evidence=mode)
        seq = (
            _opening_path(case, raw, surface, rec)
            if opening
            else _closed_path(case, surface, set(), rec)
        )
        changes = _changes(case, raw, surface, seq, window)
        if changes:
            plans[window] = case, changes
    _distinct(plans, out["windows"], raw, surface)
    for k, (_, changes) in plans.items():
        out["windows"][k].update(status="proposed", cells=len(changes))
        out["proposals"].extend(changes)
    out.update(considered=len(out["windows"]), proposed=len(plans))
    return out


def propose_transient_marks(raw, routes, *, surface, source, media, _timeline=None):
    return _propose(raw, routes, surface, source, media, _timeline, False)


def propose_transient_opening(raw, routes, *, surface, source, media, _timeline=None):
    return _propose(raw, routes, surface, source, media, _timeline, True)
