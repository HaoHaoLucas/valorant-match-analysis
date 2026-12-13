"""Move an existing future prior only with a continuously measured teammate.

Neither a player's location nor the original missing/interpolation mask is
expanded. The public entry point requires a registered surface.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from math import dist

from .trajectory_prior_paths import (
    _changes,
    _native,
    _reachable,
    _continuous,
)
from .trajectory_team_paths import carrier_conflict, observer_timeline
from .trajectory_v2 import SPEED


from .trajectory_observer_index import ObserverIndex, _allowed


def score(d, u):
    return d.get("visual_identity_scores", {}).get(u, 0)


def run_anchors(a, u):
    buckets = defaultdict(list)
    for t in a.times:
        p = a.player(t, u)
        ids = p.get("support_ids", ())
        if (
            p.get("position_source") == "prior_only"
            and len(ids) == 1
            and ids[0] in a.dets
            and p.get("method") == "v2_last_or_next_location"
            and p.get("position")
            and a.dets[ids[0]][0] > t
        ):
            buckets[ids[0]].append(t)
    for oid, ts in buckets.items():
        b, q = a.dets[oid]
        if b - ts[0] < 3000:
            continue
        yield ts, b, q


def measured(a, v, t, *, strong=False):
    p = a.player(t, v)
    if (
        p.get("position_source") not in ("tracked", "observed")
        or p.get("life_state") != "alive"
    ):
        return None
    q = _native(p, t, a.obs)
    if (
        not q
        or q.get("visual_team_uid") != a.teams[v]
        or q.get("shared_uids")
        or q.get("casualty_evidence")
        or not _allowed(a, v, q["detection_id"])
        or p.get("identity_conflict")
        or q.get("detector_score", 0) < (0.70 if strong else 0.5)
    ):
        return None
    if strong and score(q, v) < 0.8:
        return None
    return q


def evidence(a, tl, u, mask, b, anchor, rec):
    frames, times, index, teams, obs, ticks, barriers = tl
    start = mask[0]
    s, e = index[start], index[b]
    states = [f["players"][a.slots[u]] for f in frames]
    target = states[e]
    width = obs[b].get("roi_px", [0, 0, 0])[2]
    if not width or any(
        obs[t].get("roi_px", [0, 0, 0])[2] != width
        for t in ticks[bisect_left(ticks, start) : bisect_right(ticks, b)]
    ):
        rec["reject"] = "layout"
        return
    diameter = a.raw.get("avatar_diameter_px", 0) * 100 / width
    if (
        target.get("observation_ids") != [anchor["detection_id"]]
        or not 0 < diameter <= 8
        or b - start > 5500
        or len(mask) < 0.70 * (e - s)
        or not _native(target, b, obs)
        or target["position_source"] not in ("tracked", "observed")
        or anchor.get("detector_score", 0) < 0.70
        or anchor.get("visual_team_uid") not in (None, teams[u])
        or not _allowed(a, u, anchor["detection_id"])
        or anchor.get("shared_uids")
        or anchor.get("casualty_evidence")
        or target.get("identity_conflict")
    ):
        rec["reject"] = "anchor"
        return
    after = [
        t
        for t in ticks[bisect_left(ticks, b) : bisect_right(ticks, b + 1600)]
        if measured(a, u, t, strong=True)
    ]
    if (
        len(after) < 2
        or not _reachable(states, times, e, index[after[1]])
        or not _continuous(
            a.raw, frames, states, times, s, index[after[1]], barriers, obs, ticks
        )
    ):
        rec["reject"] = "unconfirmed_or_boundary"
        return
    masked = set(mask)
    for t in times[s:e]:
        p = states[index[t]]
        if (
            t != start
            and p.get("break_before")
            and p.get("position") is not None
            and states[index[t] - 1].get("position") is not None
        ):
            rec["reject"] = "break"
            return
        if t in masked:
            if (
                p.get("identity_status") != "ambiguous"
                or p.get("observation_ids")
                or p.get("position_region")
                or p.get("support_ids") != [anchor["detection_id"]]
                or dist(p["position"], target["position"]) > 0.5
            ):
                rec["reject"] = "non_static_prior"
                return
        elif (
            p.get("position") is not None and p.get("method") != "v2_visible_team_group"
        ):
            rec["reject"] = "other_fix"
            return
    active = ticks[bisect_left(ticks, start) : bisect_right(ticks, b)]
    team = [v for v in a.slots if teams[v] == teams[u] and v != u]
    candidates = []
    for v in team:
        end = a.player(b, v)
        if (
            not end.get("position")
            or dist(end["position"], target["position"]) > diameter
        ):
            continue
        if not measured(a, v, b):
            # A neutral ring is usable only as the end of a densely confirmed
            # same-team track. An opposing color is never treated as neutral.
            neutral = _native(end, b, obs)
            if (
                not neutral
                or neutral.get("visual_team_uid") is not None
                or end.get("position_source") != "observed"
                or end.get("identity_status") != "assigned"
                or score(neutral, v) < 0.8
                or v in neutral.get("suppressed_uids", ())
                or neutral.get("shared_uids")
                or neutral.get("casualty_evidence")
                or sum(
                    bool(measured(a, v, t, strong=True))
                    for t in active
                    if 0 < b - t <= 250
                )
                < 2
            ):
                continue
        curve = [
            (t, q["center_plot"], q["detection_id"])
            for t in active
            if (q := measured(a, v, t))
        ]
        if (
            len(curve) < 0.9 * len(active)
            or sum(bool(measured(a, v, t, strong=True)) for t in active)
            < 0.8 * len(active)
            or b - curve[-1][0] > 120
            or curve[0][0] - start > 120
            or max(t[0] - s0[0] for s0, t in pairwise(curve)) > 250
            or any(
                a.player(t, v).get("break_before")
                or a.player(t, v).get("life_state") != "alive"
                or a.player(t, v).get("life_segment_id") != end.get("life_segment_id")
                or a.player(t, v).get("boundary_reason")
                or a.player(t, v).get("verified_displacement")
                for t in times[s + 1 : e + 1]
            )
        ):
            continue
        if (
            dist(curve[0][1], curve[-1][1]) < 2 * diameter
            or max(dist(x, target["position"]) for _, x, _ in curve) < 10
        ):
            continue
        slots = []
        shared = []
        free_tail = []
        companions = Counter()
        contradiction = False
        for t, pt, did in curve:
            p = a.player(t, u)
            if (
                p.get("method") == "v2_visible_team_group"
                and v in p.get("identity_candidates", ())
                and did in p.get("observation_ids", ())
                and dist(p["position"], pt) <= diameter
            ):
                shared.append(t)
            extra = []
            for q in obs[t]["detections"]:
                if (
                    q.get("visual_team_uid") not in (None, teams[u])
                    or q.get("detector_score", 0) < 0.55
                    or q.get("casualty_evidence")
                    or u in q.get("suppressed_uids", ())
                ):
                    continue
                dd = dist(q["center_plot"], pt)
                if score(q, u) >= 0.80 and dd > 1.5 * diameter:
                    contradiction = True
                if not a.owners[q["detection_id"]] and dd <= diameter:
                    extra.append(q)
            rest = [x for x in team if v != x]
            if len(extra) == 1 and all(
                measured(a, x, t) or a.player(t, x)["life_state"] == "dead"
                for x in rest
            ):
                slots.append(t)
            if extra and t >= b - 800:
                free_tail.append(t)
            for x in rest:
                if (
                    measured(a, x, t)
                    and dist(pt, a.player(t, x)["position"]) <= 1.3 * diameter
                ):
                    companions[x] += 1
        if contradiction:
            continue
        if len(slots) >= 4 and slots[-1] - slots[0] >= 350:
            reason = "residual_slot"
        elif len(shared) >= 3 and shared[-1] - shared[0] >= 125:
            reason = "visible_group"
        elif (
            max(companions.values(), default=0) >= 0.80 * len(active)
            and len(free_tail) >= 3
        ):
            reason = "moving_cluster"
        else:
            continue
        candidates.append(
            (
                dist(end["position"], target["position"]),
                v,
                curve,
                reason,
                dict(
                    direct=len(curve),
                    ticks=len(active),
                    slot=len(slots),
                    shared=len(shared),
                    tail=len(free_tail),
                    companions=dict(companions),
                ),
            )
        )
    if not candidates:
        rec["reject"] = "no_cohort"
        return
    _, v, curve, reason, profile = min(candidates)
    for _, other, other_curve, _, _ in candidates:
        if other == v:
            continue
        other_points = {t: xy for t, xy, oid in other_curve}
        if any(
            dist(pt, other_points[t]) > 1.5 * diameter
            for t, pt, _ in curve
            if t in other_points
        ):
            rec["reject"] = "ambiguous_path"
            return
    # Leave all measured group members and missing cells untouched. Blend only
    # into the first observed group/fix, never across an unrelated measurement.
    end_i = index[mask[-1]] + 1
    terminal = states[end_i]
    if (
        not terminal.get("position")
        or not terminal.get("observation_ids")
        or end_i < e
        and (
            terminal.get("method") != "v2_visible_team_group"
            or v not in terminal.get("identity_candidates", ())
        )
    ):
        rec["reject"] = "terminal"
        return
    pt0 = terminal["position"]
    t0 = times[end_i]
    updates = []
    prior = None
    for t in mask:
        # Compact triangular kernel over actual observations, not held route points.
        sample = [(x, oid, 200 - abs(k - t)) for k, x, oid in curve if abs(k - t) < 200]
        if not sample:
            rec["reject"] = "empty_kernel"
            return
        denom = sum(w for _, _, w in sample)
        x = [sum(pt[j] * w for pt, oid, w in sample) / denom for j in (0, 1)]
        beta = min(1, (t0 - t) / 800)
        x = [q + beta * (p - q) for p, q in zip(x, pt0)]
        if (
            prior
            and not states[index[t]].get("break_before")
            and dist(x, prior[1]) > SPEED * (t - prior[0]) + 1e-6
        ):
            rec["reject"] = "speed"
            return
        prior = (t, x)
        updates.append(
            [t, x, [oid for _, oid, _ in sample] + terminal["observation_ids"]]
        )
    if dist(updates[-1][1], pt0) > SPEED * (t0 - mask[-1]) + 1e-6:
        rec["reject"] = "terminal_speed"
        return
    if carrier_conflict(
        a.raw,
        u,
        [{"video_ms": t, "replacement": {"position": x}} for t, x, _ in updates],
    ):
        rec["reject"] = "carrier"
        return
    rec.update(
        why=reason, companion=v, profile=profile, verified_at=after[:2], points=updates
    )


def _candidates(a, tl):
    for u in a.slots:
        for ts, b, q in run_anchors(a, u):
            rec = {"uid": u, "start": ts[0], "anchor": b}
            evidence(a, tl, u, ts, b, q, rec)
            yield rec


def propose_moving_priors(raw, routes, *, surface, _timeline=None):
    reports = []
    proposals = []
    result = dict(windows=reports, proposals=proposals)
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return result
    tl = _timeline or observer_timeline(raw, routes)
    frames, times, index, teams, obs, ticks, barriers = tl
    slots = {p["player_uid"]: i for i, p in enumerate(frames[0]["players"])}
    a = ObserverIndex(raw, routes, timeline=tl)
    for rec in _candidates(a, tl):
        uid = rec.pop("uid")
        rows = rec.pop("points", [])
        rec.update(
            player_uid=uid,
            start_ms=rec.pop("start"),
            end_ms=rec.pop("anchor"),
            status=rec.pop("reject", "surface_or_jump"),
        )
        reports.append(rec)
        if not rows:
            continue
        states = [f["players"][slots[uid]] for f in frames]
        points = {index[t]: (pt, ids) for t, pt, ids in rows}
        changes = _changes(
            raw,
            states,
            times,
            set(points),
            points,
            uid,
            surface,
            len(reports) - 1,
            True,
        )
        if not changes:
            continue
        if any(
            not _allowed(a, uid, oid)
            for change in changes
            for oid in change["replacement"]["support_ids"]
        ):
            rec["status"] = "restricted_support"
            continue
        for change in changes:
            change["replacement"].update(
                method="moving_prior_estimate",
                identity_candidates=sorted((uid, rec["companion"])),
            )
        rec["status"] = "proposed"
        proposals.extend(changes)
    result.update(
        considered=len(reports),
        proposed=sum(r["status"] == "proposed" for r in reports),
    )
    return result
