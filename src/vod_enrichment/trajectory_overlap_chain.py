"""Link intermittent, independently observed secondary centers through short occlusions."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _estimate, _safe_edges
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_pair_identity import ambiguous_pair
from .trajectory_overlap_recovery import _missing
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict


def _eligible(s, uid, t):
    p = s.player(t, uid)
    return _missing(s, t, uid) or (
        p.get("method") == "overlapping_center_estimate"
        and p.get("position")
        and not p.get("boundary_reason")
        and s.continuous([t], uid)
    )


def _span(s, uid, others, times):
    segment = s.player(times[0], uid).get("life_segment_id")
    for i, t in enumerate(times):
        p = s.player(t, uid)
        if (
            i
            and t - times[i - 1] > 120
            or not _eligible(s, uid, t)
            or p.get("life_segment_id") != segment
        ):
            return False
        if t not in s.obs:
            continue
        if any(
            s.player(t, v).get("life_state") != "dead"
            and not s.player(t, v).get("position")
            for v in others
        ):
            return False
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for d in s.obs[t]["detections"]
        ):
            return False
    return True


def _candidate(s, surface, uid, others, t):
    peers = {}
    for v in others:
        c = _center(s, surface, uid, t, v, (), False)
        if not c or not s.continuous([t], v):
            continue
        d = s.dets[c[1]][1]
        if d.get("center_px"):
            peers[v] = (c[1], d["center_px"], _root(s, t, v, peer=True))
    if not peers:
        return
    reserved = {oid for v in others for oid in s.player(t, v).get("support_ids", ())}
    choices = []
    for d in s.obs[t]["detections"]:
        oid = d["detection_id"]
        if (
            oid in reserved
            or s.owners.get(oid)
            or not _allowed(s, uid, oid)
            or not _ordinary(d)
            or d.get("visual_team_uid") != s.teams[uid]
            or d.get("detector_score", 0) < 0.50
            or not d.get("center_px")
            or surface.distance_at(d["center_plot"]) > 1.25
        ):
            continue
        distance, v = min(
            (dist(d["center_px"], px) / s.raw["avatar_diameter_px"], v)
            for v, (_, px, _) in peers.items()
        )
        if not 0.20 <= distance <= 1.02:
            continue
        front, _, strong = peers[v]
        if any(_score(d, w) > 0.65 for w in others if w != v):
            continue
        choices.append(
            (t, d["center_plot"], [oid, front], v, strong, d["detector_score"])
        )
    if not choices:
        return
    best = max(choices, key=lambda x: (x[4], x[5]))
    if any(dist(best[1], q[1]) > 2.5 for q in choices):
        return
    return best


def _runs(s, surface, uid, others):
    run = []
    for t in s.ot:
        if not _eligible(s, uid, t):
            continue
        hit = _candidate(s, surface, uid, others, t)
        if not hit:
            continue
        if run:
            last, xy = run[-1][:2]
            if (
                t - last > 1800
                or dist(xy, hit[1]) > 1.8 + 0.005 * (t - last)
                or not _span(s, uid, others, s.times[s.index[last] : s.index[t] + 1])
            ):
                yield run
                run = []
        run.append(hit)
    if run:
        yield run


def _reachable(s, uid, edge, xy, step):
    # A break on a blank disables the ordinary adjacent-frame speed check.
    # Check both the nearest observed position and the nearest identified
    # portrait, even if a weak last-slot assignment lies between them.
    i = edge + step
    first = True
    measured = False
    while 0 <= i < len(s.times):
        t = s.times[i]
        dt = abs(t - s.times[edge])
        if dt > 2500:
            break
        p = s.player(t, uid)
        if p.get("life_segment_id") != s.player(s.times[edge], uid).get(
            "life_segment_id"
        ):
            break
        if (
            not measured
            and p.get("position")
            and (
                p.get("position_source") in ("observed", "tracked")
                or p.get("method") == "overlapping_center_estimate"
            )
        ):
            if dist(p["position"], xy) > 3 + dt * 0.008:
                return False
            measured = True
        if p.get("position_source") == "observed" and p.get("position"):
            direct = _root(s, t, uid)
            if (first or direct) and dist(p["position"], xy) > 3 + dt * (
                0.008 if direct else 0.018
            ):
                return False
            if direct:
                break
            first = False
        i += step
    return True


def _plan(s, surface, uid, others, run):
    start, end = run[0][0], run[-1][0]
    a, b = s.index[start], s.index[end]
    times = s.times[a : b + 1]
    if end - start < 1200 or len(run) < 10:
        return
    if not any(s.player(t, uid).get("position") is None for t in times) or not _span(
        s, uid, others, times
    ):
        return
    ticks = s.ot[bisect_left(s.ot, start) : bisect_right(s.ot, end)]
    strong = sum(row[4] for row in run)
    if len(run) < 0.27 * len(ticks) or strong < 0.35 * len(run):
        return
    if sum(r[5] >= 0.65 for r in run) < 0.5 * len(run):
        return
    path = _knots([r[:4] for r in run])
    stamps = [r[0] for r in path]
    if (
        len(path) < 0.85 * len(run)
        or stamps[-1] != end
        or max(y - x for x, y in pairwise(stamps)) > 1800
    ):
        return
    foreground = sorted({r[3] for r in run})
    if not _reachable(s, uid, a, path[0][1], -1) or not _reachable(
        s, uid, b, path[-1][1], 1
    ):
        return
    for v in foreground:
        hits = [s.index[r[0]] for r in run if r[3] == v]
        if not s.continuous(s.times[hits[0] : hits[-1] + 1], v):
            return
    changes = {}
    for i in range(a, b + 1):
        t = s.times[i]
        old = s.player(t, uid)
        xy, ids = _sample(path, stamps, t)
        if surface.distance_at(xy) > 1.5 or old.get("rejected_prior_id") in ids:
            return
        if t in s.obs:
            for d in s.obs[t]["detections"]:
                if (
                    d.get("visual_team_uid") == s.teams[uid]
                    and _score(d, uid) >= 0.7
                    and d.get("detector_score", 0) >= 0.65
                    and dist(xy, d["center_plot"]) > 5
                ):
                    return
        if not any(
            (pos := s.player(t, v).get("position")) and dist(pos, xy) < 4.5
            for v in foreground
        ):
            return
        if old.get("position"):
            if dist(old["position"], xy) > 2.5:
                return
            continue
        changes[i] = _estimate(
            old, xy, ids, "overlap_chain_estimate", 6, related=foreground, hold=True
        )
    if (
        not changes
        or ambiguous_pair(s, uid, changes, run)
        or not _safe_edges(s, uid, changes)
        or carrier_conflict(
            s.raw,
            uid,
            [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
        )
    ):
        return
    return dict(
        uid=uid,
        kind="overlap_chain_estimate",
        start=start,
        end=end,
        foreground=foreground,
        reason="switch" if len(foreground) > 1 else "intermittent",
        strong=strong,
        ticks=len(ticks),
        native_pairs=len(run),
    ), changes


def _compatible(s, left, right):
    # Break flags on withheld frames must not hide a jump between two
    # independently proposed runs. Compare only their closest changed points.
    a, b = max(left), min(right)
    dt = s.times[b] - s.times[a]
    if dt > 1200 or left[a].get("life_segment_id") != right[b].get("life_segment_id"):
        return True
    return dist(left[a]["position"], right[b]["position"]) <= 3 + 0.008 * dt


def _consistent(s, plans):
    # Prefer the run supported by more native pairs. On a tie use the number
    # of direct foreground portraits and retain chronological order.
    ranked = sorted(plans, key=lambda p: (-p[0]["native_pairs"], -p[0]["strong"]))
    kept = []
    for report, changes in ranked:
        if all(
            _compatible(s, changes, other)
            if report["end"] < prior["start"]
            else _compatible(s, other, changes)
            for prior, other in kept
        ):
            kept.append((report, changes))
    return sorted(kept, key=lambda p: p[0]["start"])


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    receipt = dict(windows=[], applied_cells=0)
    if s is None:
        return receipt
    staged = []
    for uid in s.teams:
        others = [v for v in s.teams if v != uid and s.teams[v] == s.teams[uid]]
        plans = []
        for run in _runs(s, surface, uid, others):
            plan = _plan(s, surface, uid, others, run)
            if plan:
                plans.append(plan)
        plans = _consistent(s, plans)
        if plans and _safe_edges(
            s, uid, {i: p for _, changes in plans for i, p in changes.items()}
        ):
            staged.extend(plans)
    for report, changes in staged:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[report["uid"]]] = p
        receipt["windows"].append(
            dict(report, status="accepted", applied_cells=len(changes))
        )
        receipt["applied_cells"] += len(changes)
    return receipt
