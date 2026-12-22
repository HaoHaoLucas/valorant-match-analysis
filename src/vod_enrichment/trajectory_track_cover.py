"""Resolve short mirror collisions when a second center separates from a teammate."""

from itertools import groupby, pairwise
from math import dist
from statistics import median

from .trajectory_branch_paths import _arbitrate
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_track_mirror import _clear


def _stable(s, u, times):
    return (
        s.native_span(u, times)
        and s.continuous(times, u, conditional=True)
        and s.player(times[-1], u)["life_state"] == "alive"
        and all(
            s.player(a, u)["life_state"] != "alive"
            or s.player(b, u)["life_state"] == "alive"
            for a, b in pairwise(times)
        )
    )


def _dispute(s, u, v, times):
    site = s.player(times[0], u)["position"]
    roots = []
    shared = []
    for t in times:
        p = s.player(t, u)
        if dist(site, p["position"]) > 2 or p.get("boundary_reason"):
            return
        ids = p.get("observation_ids", ())
        if not ids:
            if p.get("method") not in ("v2_last_or_next_location", "v2_bracket"):
                return
            continue
        if (
            len(ids) != 1
            or not _allowed(s, u, ids[0])
            or p.get("method")
            not in ("v2_track_assignment", "native_portrait_evidence")
        ):
            return
        oid = ids[0]
        stamp, d = s.dets[oid]
        if (
            stamp != t
            or not _ordinary(d)
            or d.get("detector_score", 0) < 0.7
            or dist(p["position"], d["center_plot"]) > 0.5
        ):
            return
        roots.append(oid)
        if v in s.owners[oid]:
            shared.append(oid)
    if len(roots) < 8 or not _stable(s, u, times):
        return
    if any(
        set(s.player(t, u).get("support_ids", ())) - set(roots) for t in times
    ) or any(
        set(roots).intersection(s.player(t, u).get("identity_support_ids", ()))
        for t in s.times
        if t < times[0] or t > times[-1]
    ):
        return
    if shared:
        if (
            len(shared) < 5
            or not _stable(s, v, times)
            or any(
                s.player(t, u)["life_state"] != s.player(t, v)["life_state"]
                or not s.player(t, v).get("position")
                or dist(s.player(t, v)["position"], site) > 3
                for t in times
            )
        ):
            return
        hits = [
            s.player(t, v)["observation_ids"][0]
            for t in times
            if t > s.dets[roots[-1]][0] and t in s.obs and _root(s, t, v)
        ]
        if len(hits) < 3:
            return
        return roots, shared, hits
    # When the mirror was never assigned, require rival-colored evidence,
    # a persistent competing vote and independent positions of every other ally.
    if not s.native_span(v, times) or any(
        s.player(t, v).get("position")
        or s.player(t, v).get("life_state") != "alive"
        or s.player(t, v).get("life_segment_id")
        != s.player(times[0], v).get("life_segment_id")
        or s.player(t, v).get("verified_displacement")
        or s.player(t, v).get("verified_life_return")
        or s.player(t, v).get("boundary_reason")
        or (v, t) in s.barriers
        for t in times
    ):
        return
    boxes = [s.dets[o][1] for o in roots]
    if (
        any(d.get("visual_team_uid") == s.teams[u] for d in boxes)
        or sum(_score(d, v) > 0.6 for d in boxes) < 5
        or not any(
            d.get("visual_team_uid") == s.teams[v] and _score(d, v) > 0.85
            for d in boxes
        )
        or any(s.owners[o] != [u] for o in roots)
    ):
        return
    return roots, [], []


def _witnesses(s, surface, u, ticks, roots, shared):
    hits = []
    for t in ticks:
        found = []
        for d in s.obs[t]["detections"]:
            oid = d["detection_id"]
            if d.get("named_pov_evidence", {}).get("player_uid") == u or (
                oid not in roots
                and _ordinary(d)
                and _score(d, u) >= 0.8
                and d.get("detector_score", 0) >= 0.6
                and d.get("visual_team_uid") in (None, s.teams[u])
            ):
                return
            if (
                oid in roots
                or not _ordinary(d)
                or not _allowed(s, u, oid)
                or d.get("detector_score", 0) < 0.8
            ):
                continue
            if (
                d.get("visual_team_uid") not in (None, s.teams[u])
                or surface.distance_at(d["center_plot"]) > 1.5
            ):
                continue
            if shared:
                owners = s.owners[oid]
                if (
                    _score(d, u) < 0.1
                    or _score(d, u) < max(d["visual_identity_scores"].values())
                    or d.get("visual_team_uid") != s.teams[u]
                    or len(owners) != 1
                ):
                    continue
                w = owners[0]
                p = s.player(t, w)
                if (
                    s.teams[w] != s.teams[u]
                    or p.get("position_source") != "group_shared"
                    or len(p.get("observation_ids", ())) < 2
                    or not _clear(s, w, [t])
                ):
                    continue
            elif not s.replacement_center(u, oid) or d["detector_score"] < 0.9:
                continue
            found.append(oid)
        if found:
            hits.append((t, found))
    return hits


def _track(s, surface, u, w, times, ticks, roots, hits, shared):
    if not _stable(s, w, times):
        return
    rows = {}
    for t in ticks:
        c = _center(s, surface, u, t, w, roots, True)
        if c:
            rows[t] = (t, c[0], [c[1]], 1)
    if len(rows) < 0.8 * len(ticks) or sum(
        _root(s, t, w, peer=True) for t in rows
    ) < 0.5 * len(ticks):
        return
    witnesses = []
    for t, ids in hits:
        if not s.player(t, w).get("position") or (shared and t not in rows):
            continue
        for oid in ids:
            d = s.dets[oid][1]
            if 1 <= dist(s.player(t, w)["position"], d["center_plot"]) <= 3.5:
                witnesses.append(oid)
    if len(witnesses) < (3 if shared else 4):
        return
    stamps = [s.dets[o][0] for o in witnesses]
    boxes = [s.dets[o][1] for o in witnesses]
    if any(not 0 < b - a <= 150 for a, b in pairwise(stamps)) or any(
        dist(a["center_plot"], b["center_plot"]) > 1 for a, b in pairwise(boxes)
    ):
        return
    if shared:
        if (
            sum(_score(d, u) > 0.3 for d in boxes) < 2
            or len({s.owners[o][0] for o in witnesses}) != 1
            or not _clear(
                s,
                s.owners[witnesses[0]][0],
                s.times[s.index[stamps[0]] : s.index[stamps[-1]] + 1],
            )
        ):
            return
    elif (
        ticks[-1] != stamps[-1]
        or sum(d.get("visual_team_uid") == s.teams[u] for d in boxes) < 2
        or any(not _root(s, t, w) for t in stamps[:2])
    ):
        return
    # A group-owned center can support a short ambiguous hold, but must
    # remain assigned to its original owner. Check it against the local
    # foreground at every frame, including the conditional prefix.
    center = [median(d["center_plot"][axis] for d in boxes) for axis in (0, 1)]
    points = []
    for _, part in groupby(
        times, lambda t: (s.player(t, u)["life_state"], s.player(t, w)["life_state"])
    ):
        part = list(part)
        local = [rows[t] for t in part if t in rows]
        knots = _knots(local)

        kt = [r[0] for r in knots]
        if len(kt) < 3 or any(
            b - a > 300 for a, b in pairwise([part[0], *kt, part[-1]])
        ):
            return
        for t in part:
            xy, ids = _sample(knots, kt, min(kt[-1], max(kt[0], t)))
            if shared:
                if dist(center, xy) > 5 or surface.distance_at(center) > 1.5:
                    return
                xy = center
            if dist(xy, s.player(t, u)["position"]) < 12:
                return
            points.append((t, xy, ids))
    return points, witnesses


def _proposal(s, surface, u, v, times):
    disputed = _dispute(s, u, v, times)
    if not disputed:
        return
    roots, shared, calibration = disputed
    ticks = [t for t in times if t in s.obs]
    hits = _witnesses(s, surface, u, ticks, roots, shared)
    if not hits:
        return
    paths = []
    for w in s.teams:
        if u == w or s.teams[u] != s.teams[w]:
            continue
        if not shared and not (
            all(s.player(t, w)["life_state"] == "dead" for t in times)
            or (
                _clear(s, w, times)
                and sum(_root(s, t, w) for t in ticks) >= 0.65 * len(ticks)
            )
        ):
            return
        result = _track(s, surface, u, w, times, ticks, roots, hits, shared)
        if result:
            paths.append(result)
    if len(paths) != 1:
        return
    points, anchors = paths[0]
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="separating_mirror",
        opening=bool(shared),
        start=times[0],
        end=times[-1],
        anchors=anchors,
        other_owner=v,
        calibration_ids=calibration,
        points=points,
        attribution_only_ids=shared,
        rejected_roots=roots,
        radius=7,
    )


def _plans(s, surface):
    for u in s.teams:
        agent = s.roster[u].get("agent")
        rivals = [
            v
            for v in s.teams
            if s.teams[v] != s.teams[u] and s.roster[v].get("agent") == agent
        ]
        if not agent or len(rivals) != 1:
            continue
        for placed, group in groupby(
            s.times, lambda t: bool(s.player(t, u).get("position"))
        ):
            if not placed:
                continue
            times = list(group)
            if 800 <= times[-1] - times[0] <= 1800 and s.player(times[0], u).get(
                "break_before"
            ):
                plan = _proposal(s, surface, u, rivals[0], times)
                if plan:
                    yield plan


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    from .trajectory_opening_release import repair as release
    from .trajectory_bracket_bends import repair as bends
    from .trajectory_gap_contacts import repair as contacts

    receipt = _arbitrate(s, list(_plans(s, surface)), surface=surface)
    for refine in (release, bends, contacts):
        update = refine(raw, routes, source, surface=surface)
        receipt["windows"].extend(update["windows"])
        receipt["applied_cells"] += update["applied_cells"]
    return receipt
