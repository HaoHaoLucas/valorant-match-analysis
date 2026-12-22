"""Recover a missing teammate only where a second native center persists."""

from collections import Counter
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_branch_paths import _arbitrate, _estimate, _safe_edges
from .trajectory_covered_survivor import proposals as survivor_proposals
from .trajectory_hole_paths import _knots, _center
from .trajectory_observer_index import _root, _score, _allowed
from .trajectory_opening_paths import _sample
from .trajectory_pair_identity import ambiguous_pair
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene, _coverage
from .trajectory_reacquisition import _windows, _reject
from .trajectory_team_paths import carrier_conflict

_GAPS = (
    None,
    "unsupported_identity_prior",
    "expired_observer_prior",
    "vacated_prior_site",
)


def _missing(s, t, uid):
    p = s.player(t, uid)
    return (
        p.get("position") is None
        and p.get("position_source") is None
        and p.get("identity_status") == "unassigned"
        and p.get("method") in _GAPS
        and not any(
            p.get(k)
            for k in (
                "identity_candidates",
                "position_candidates",
                "native_neighbor_ids",
                "boundary_reason",
                "observation_ids",
                "support_ids",
                "identity_support_ids",
            )
        )
        and s.continuous([t], uid)
    )


def _hit(s, surface, t, uid, others):
    """A second box must be distinct from a directly identified teammate."""
    dets = s.obs[t]["detections"]
    if any(d.get("named_pov_evidence", {}).get("player_uid") == uid for d in dets):
        return
    candidates = []
    for v in others:
        if not _root(s, t, v) or not s.continuous([t], v):
            continue
        oid = s.player(t, v)["observation_ids"][0]
        front = s.dets[oid][1]
        if (
            not _ordinary(front)
            or not _allowed(s, uid, oid)
            or not front.get("center_px")
        ):
            continue
        for box in dets:
            did = box["detection_id"]
            if (
                s.owners.get(did)
                or not _allowed(s, uid, did)
                or not _ordinary(box)
                or box.get("visual_team_uid") != s.teams[uid]
                or box.get("detector_score", 0) < 0.58
                or not box.get("center_px")
                or surface.distance_at(box["center_plot"]) > 1.5
            ):
                continue
            separation = (
                dist(box["center_px"], front["center_px"]) / s.raw["avatar_diameter_px"]
            )
            if not 0.20 <= separation <= 0.94:
                continue
            if any(_score(box, w) > 0.65 for w in others if w != v):
                continue
            candidates.append((separation, v, box, oid))
    if not candidates:
        return
    _, v, box, oid = min(candidates, key=lambda x: x[0])
    if any(dist(box["center_plot"], d["center_plot"]) > 2 for _, _, d, _ in candidates):
        return
    if any(
        _score(d, uid) > 0.70
        and d.get("detector_score", 0) > 0.65
        and d.get("visual_team_uid") == s.teams[uid]
        and dist(d["center_plot"], box["center_plot"]) > 5
        for d in dets
    ):
        return
    return t, box["center_plot"], [box["detection_id"], oid], v


def _live_gap(s, uid, peer, times):
    # Withholding a prior marks every missing frame as a break. Keep these
    # flags in the result and validate the view, life and movement separately.
    segment = s.player(times[0], uid).get("life_segment_id")
    return (
        s.continuous(times, peer)
        and all(
            _missing(s, t, uid) and s.player(t, uid).get("life_segment_id") == segment
            for t in times
        )
        and all(b - a <= 120 for a, b in pairwise(times))
    )


def _segments(s, uid, others, surface):
    run = []
    for t in s.ot:
        if not _missing(s, t, uid):
            continue
        if any(
            s.player(t, v).get("life_state") != "dead"
            and not s.player(t, v).get("position")
            for v in others
        ):
            continue
        hit = _hit(s, surface, t, uid, others)
        if not hit:
            continue
        if run:
            last, xy, _, v = run[-1]
            if (
                t - last > 1200
                or v != hit[3]
                or dist(xy, hit[1]) > 2 + 0.006 * (t - last)
                or not _live_gap(s, uid, v, s.times[s.index[last] : s.index[t] + 1])
            ):
                yield run
                run = []
        run.append(hit)
    if run:
        yield run


def _plan(s, surface, uid, run):
    start, end = run[0][0], run[-1][0]
    a, b = s.index[start], s.index[end]
    peer = run[0][3]
    times = s.times[a : b + 1]
    if len(run) < 10 or end - start < 1000 or not _live_gap(s, uid, peer, times):
        return
    ticks = [t for t in s.ot if start <= t <= end]
    if len(run) < 0.45 * len(ticks):
        return
    for t in ticks:
        if any(
            s.player(t, v).get("life_state") != "dead"
            and not s.player(t, v).get("position")
            for v in s.teams
            if v != uid and s.teams[v] == s.teams[uid]
        ):
            return
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == uid
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    boxes = [s.dets[ids[0]][1] for _, _, ids, _ in run]
    path = _knots(run)
    stamps = [r[0] for r in path]
    if (
        len(path) < 0.85 * len(run)
        or stamps[-1] != end
        or max(y - x for x, y in pairwise(stamps)) > 1200
    ):
        return
    # An intermittent second center must stay aligned to the same measured
    # peer through every longer gap. A competing portrait vetoes the window.
    for left, right in pairwise(stamps):
        if right - left <= 450:
            continue
        witnesses = [
            t
            for t in ticks
            if left < t < right
            and _root(s, t, peer)
            and _center(s, surface, uid, t, peer, (), False)
        ]
        if (
            not witnesses
            or max(y - x for x, y in pairwise([left, *witnesses, right])) > 300
        ):
            return
    changes = {}
    for i in range(a, b + 1):
        t = s.times[i]
        xy, ids = _sample(path, stamps, t)
        if (
            surface.distance_at(xy) > 1.5
            or not s.player(t, peer).get("position")
            or dist(s.player(t, peer)["position"], xy) > 5
        ):
            return
        for d in s.obs.get(t, {}).get("detections", ()):
            if (
                d.get("visual_team_uid") == s.teams[uid]
                and _score(d, uid) >= 0.7
                and d.get("detector_score", 0) >= 0.65
                and dist(xy, d["center_plot"]) > 5
            ):
                return
        old = s.player(t, uid)
        if old.get("rejected_prior_id") in ids:
            return
        changes[i] = _estimate(
            old, xy, ids, "overlapping_center_estimate", 6, related=[peer], hold=True
        )
    if ambiguous_pair(s, uid, changes, run):
        return
    if not _safe_edges(s, uid, changes) or carrier_conflict(
        s.raw,
        uid,
        [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
    ):
        return
    return dict(
        uid=uid,
        kind="overlapping_center_estimate",
        foreground=peer,
        start=start,
        end=end,
        native_pairs=len(run),
        ticks=len(ticks),
        median_score=median(d["detector_score"] for d in boxes),
        votes=sum(_score(d, uid) > 0.05 for d in boxes),
        travel=dist(path[0][1], path[-1][1]),
    ), changes


def _disputed(s, surface, uid, others, window):
    """Replace a rejected stationary track only with persistent, independent pairs."""
    a, b, roots, _, pos, boxes = window
    times = s.times[a : b + 1]
    if not 1200 <= times[-1] - times[0] <= 11000 or not s.continuous(times, uid):
        return
    if _reject(s, uid, roots, pos, boxes, surface):
        return
    ticks = [t for t in s.ot if times[0] <= t <= times[-1]]
    hits = []
    for t in ticks:
        if any(
            s.player(t, v).get("life_state") != "dead"
            and not s.player(t, v).get("position")
            for v in others
        ):
            return
        hit = _hit(s, surface, t, uid, others)
        if hit and dist(pos, hit[1]) > 8:
            hits.append(hit)
    if len(hits) < 12:
        return
    peer, count = Counter(h[3] for h in hits).most_common(1)[0]
    if count < max(12, 0.85 * len(hits), 0.25 * len(ticks)):
        return
    pairs = [h for h in hits if h[3] == peer]
    pts = [h[0] for h in pairs]
    if (
        pts[0] - times[0] > 850
        or times[-1] - pts[-1] > 850
        or max(y - x for x, y in pairwise(pts)) > 2200
        or pts[-1] - pts[0] < 1000
    ):
        return
    path = _coverage(s, surface, uid, roots, times, ticks, peer)
    if not path:
        return
    points = []
    for t, (xy, ids) in zip(times, path, strict=True):
        if dist(pos, xy) < 8:
            return
        for d in s.obs.get(t, {}).get("detections", ()):
            if d.get("named_pov_evidence", {}).get("player_uid") == uid:
                return
            if (
                d["detection_id"] not in roots
                and _score(d, uid) >= 0.7
                and d.get("detector_score", 0) >= 0.65
                and d.get("visual_team_uid") == s.teams[uid]
                and dist(xy, d["center_plot"]) > 5
            ):
                return
        points.append((t, xy, ids))
    # An opening prior can depend on the first rejected detection before
    # the HUD confirms life. Keep its conditional state and full uncertainty.
    opening = False
    if (
        a
        and times[0] - s.times[0] <= 1000
        and all(
            s.player(t, uid).get("method") == "v2_last_or_next_location"
            and s.player(t, uid).get("life_state") == "unknown"
            and s.player(t, uid).get("conditional_alive") is True
            and roots.intersection(s.player(t, uid).get("support_ids", ()))
            for t in s.times[:a]
        )
    ):
        prefix = s.times[: a + 1]
        if not s.continuous(prefix, uid, opening=True) or not s.continuous(
            prefix, peer, opening=True
        ):
            return
        if any(
            not s.player(t, peer).get("position")
            or dist(s.player(t, peer)["position"], points[0][1]) > 4
            for t in prefix
        ):
            return
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for t in prefix
            for d in s.obs.get(t, {}).get("detections", ())
        ):
            return
        opening = True
        points = [(t, points[0][1], points[0][2]) for t in s.times[:a]] + points
    return dict(
        uid=uid,
        kind="reacquired_team_estimate",
        reason="persistent_second_center",
        opening=opening,
        foreground=[peer],
        start=points[0][0],
        end=times[-1],
        radius=8,
        points=points,
        anchors=[h[2][0] for h in pairs],
        native_pairs=len(pairs),
        rejected_roots=sorted(roots),
    )


def _alternatives(s, surface):
    yield from survivor_proposals(s, surface)
    for uid in s.teams:
        others = [v for v in s.teams if v != uid and s.teams[v] == s.teams[uid]]
        for window in _windows(s, uid):
            plan = _disputed(s, surface, uid, others, window)
            if plan:
                yield plan


def repair(raw, routes, source, *, surface):
    """Resolve existing assignments first and stage missing cells on one frozen grid."""
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    receipt = _arbitrate(s, list(_alternatives(s, surface)), surface=surface)
    # Keep original detection ownership frozen. Rejected boxes are never
    # released as candidates for another player in this pass.
    staged = []
    for uid in s.teams:
        others = [v for v in s.teams if v != uid and s.teams[v] == s.teams[uid]]
        pending = []
        for run in _segments(s, uid, others, surface):
            result = _plan(s, surface, uid, run)
            if not result:
                continue
            pending.append(result)
        # Two individually safe proposals can create an unsafe join if they
        # fill adjacent empty intervals on different foreground tracks.
        combined = {i: p for _, changes in pending for i, p in changes.items()}
        if combined and _safe_edges(s, uid, combined):
            staged.extend(pending)
    for report, changes in staged:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[report["uid"]]] = p
        receipt["windows"].append(
            dict(report, status="accepted", applied_cells=len(changes))
        )
        receipt["applied_cells"] += len(changes)
    return receipt
