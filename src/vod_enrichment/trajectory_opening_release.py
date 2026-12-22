"""Use the first verified separation to constrain an ambiguous opening."""

from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate, _estimate, _safe_edges
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_opening_group import _windows, _proposal as _group_proposal
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_track_spawn import _track


def _release(s, u):
    hits = []
    for t in s.ot:
        if t - s.times[0] > 18000:
            break
        if _root(s, t, u):
            hits.append(t)
            if len(hits) == 3:
                span = s.times[s.index[hits[0]] : s.index[t] + 1]
                if (
                    t - hits[0] <= 850
                    and s.continuous(span, u)
                    and s.native_span(u, span)
                ):
                    return hits[0], [s.player(z, u)["observation_ids"][0] for z in hits]
                break


def _join(points, edge, target):
    """Blend the last short span into the measured endpoint."""
    start, xy, ids = next(p for p in points if p[0] >= edge - 450)
    for t, pos, support in points:
        if t <= start:
            yield t, pos, support
        else:
            f = (t - start) / (edge - start)
            yield t, [a + f * (b - a) for a, b in zip(xy, target)], ids


def _mirror(s, surface, u, v):
    """Require a same-agent opponent at every weak, uncoloured opening box."""
    start = s.times[0]
    origin = s.player(start, u)
    if not origin.get("observation_ids") or not origin.get("position"):
        return
    other = s.player(start, v).get("position")
    if not other or dist(other, origin["position"]) > 1.5:
        return
    release = _release(s, u)
    if not release or not 800 <= release[0] - start <= 3000:
        return
    edge, verified = release
    target = s.player(edge, u)["position"]
    span = s.times[: s.index[edge] + 1]
    if dist(target, other) < 15 or any(
        not s.continuous(span, w, opening=True) or not s.native_span(w, span)
        for w in (u, v)
    ):
        return
    times = span[:-1]
    ticks = [t for t in times if t in s.obs]
    rival = [s.player(t, v)["observation_ids"][0] for t in ticks if _root(s, t, v)]
    if len(rival) < 3:
        return
    roots = []
    for t in times:
        p = s.player(t, u)
        ids = p.get("observation_ids", ())
        if not ids:
            if p.get("method") != "v2_bracket":
                return
            continue
        if len(ids) != 1 or t - start > 400 or not _allowed(s, u, ids[0]):
            return
        oid = ids[0]
        time, box = s.dets[oid]
        peer = s.player(t, v).get("position")
        if (
            time != t
            or s.owners[oid] != [u]
            or not _ordinary(box)
            or box.get("visual_team_uid") is not None
            or _score(box, u) >= 0.8
            or not peer
            or dist(peer, box["center_plot"]) > 1.5
            or dist(peer, other) > 3
        ):
            return
        roots.append(oid)
    paths = [
        path
        for w in s.teams
        if w != u
        and s.teams[w] == s.teams[u]
        and (path := _track(s, surface, u, w, times, ticks, roots))
    ]
    if len(paths) != 1:
        return
    points, witnesses = paths[0]
    if dist(points[-1][1], target) > 3 or any(
        _conflict(s, u, t, xy, roots) for t, xy, _ in points
    ):
        return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="opening_mirror",
        opening=True,
        start=start,
        end=times[-1],
        anchors=verified[:1],
        rejected_roots=roots,
        calibration_ids=rival + verified[1:] + witnesses,
        points=list(_join(points, edge, target)),
        radius=7,
    )


_MISSING = {"expired_observer_prior", "unsupported_identity_prior"}


def _departure(s, u):
    """Only long opening absences ending in an independently observed split."""
    if s.player(s.times[0], u).get("method") not in _MISSING:
        return
    hits = []
    for t in s.ot:
        if t - s.times[0] > 18000:
            break
        if _root(s, t, u):
            hits.append(t)
            if len(hits) == 3:
                break
    if len(hits) < 3 or hits[0] - s.times[0] < 7000 or hits[-1] - hits[0] > 2500:
        return
    span = s.times[s.index[hits[0]] : s.index[hits[-1]] + 1]
    if not s.native_span(u, span) or not s.continuous(span, u):
        return
    edge = next(
        t for t in s.ot if t >= hits[0] - 450 and s.player(t, u).get("observation_ids")
    )
    contact = s.player(edge, u)
    target = contact.get("position")
    bridge = s.times[s.index[edge] : s.index[hits[0]] + 1]
    if (
        # No edits in this short contact interval. A tracker can alternate
        # between shared and held positions before the portrait separates.
        not valid_point(target)
        or any(
            s.player(z, u).get("life_segment_id") != contact.get("life_segment_id")
            or not s.continuous([z], u)
            or not s.player(z, u).get("position")
            or dist(s.player(z, u)["position"], target) > 3
            or s.player(z, u).get("boundary_reason")
            not in (None, "unsupported_prior_reacquisition")
            or (
                s.player(z, u).get("break_before")
                and z != edge
                and s.player(z, u).get("method")
                not in ("v2_visible_team_group", "v2_last_or_next_location")
            )
            for z in bridge
        )
        or any(b - a > 120 for a, b in pairwise(bridge))
        or not s.native_span(u, bridge)
    ):
        return
    times = s.times[: s.index[edge]]
    if sum(s.player(t, u).get("method") in _MISSING for t in times) < 0.5 * len(times):
        return
    return edge, target, [s.player(t, u)["observation_ids"][0] for t in hits]


def _support(s, surface, u, v, times):
    rows = []
    roots = witnesses = 0
    for t in times:
        c = _center(s, surface, u, t, v, (), True)
        if c:
            rows.append((t, c[0], [c[1]], 1))
            roots += _root(s, t, v, peer=True)
        xy = s.player(t, v).get("position")
        if xy and any(
            _ordinary(d)
            and d.get("visual_team_uid") == s.teams[u]
            and d.get("detector_score", 0) >= 0.5
            and 0.7 <= dist(xy, d["center_plot"]) <= 3
            and _allowed(s, u, d["detection_id"])
            and s.replacement_center(u, d["detection_id"])
            and not s.owners.get(d["detection_id"])
            for d in s.obs[t]["detections"]
        ):
            witnesses += 1
    return rows, roots, witnesses


def _paths(s, surface, u, group, peers):
    """One hidden portrait needs repeated second boxes. Two need a compact moving pair."""
    edge = min(g[0] for g in group.values())
    ticks = [t for t in s.ot if t < edge]
    if len(ticks) < 50:
        return
    support = {v: _support(s, surface, u, v, ticks) for v in peers}
    for v, (rows, roots, witnesses) in support.items():
        if (
            len(rows) < 0.55 * len(ticks)
            or roots < 0.5 * len(ticks)
            or edge - rows[-1][0] > 450
            or dist(rows[0][1], rows[-1][1]) < 8
        ):
            continue
        if len(group) == 1:
            if witnesses >= 0.15 * len(ticks) and dist(rows[-1][1], group[u][1]) < 3:
                yield [v], rows
            continue
        if len(rows) < 0.85 * len(ticks):
            continue
        for w, (other, _, _) in support.items():
            if w == v or len(other) < 0.45 * len(ticks):
                continue
            # Both foreground portraits must move together, including between detections.
            start = max(rows[0][0], other[0][0])
            span = s.times[s.index[start] : s.index[edge]]
            if not s.continuous(span, w) or not s.native_span(w, span):
                continue
            if any(
                not (a := s.player(t, v).get("position"))
                or not (b := s.player(t, w).get("position"))
                or dist(a, b) > 3.6
                for t in span
            ):
                continue
            if any(dist(rows[-1][1], target) > 4 for _, target, _ in group.values()):
                continue
            paired = {t: (xy, ids) for t, xy, ids, _ in other}
            path = []
            for t, xy, ids, _ in rows:
                if t < start:
                    continue
                if t in paired:
                    pos, extra = paired[t]
                    xy = [(a + b) / 2 for a, b in zip(xy, pos)]
                    ids = ids + extra
                path.append((t, xy, ids, 1))
            if path:
                yield [v, w], path


def _changes(s, surface, u, release, peers, path):
    edge, target, anchors = release
    knots = _knots(path)
    stamps = [r[0] for r in knots]
    if (
        len(knots) < 10
        or edge - stamps[-1] > 450
        or any(b - a > 2000 for a, b in pairwise(stamps))
    ):
        return
    span = s.times[s.index[stamps[0]] : s.index[edge] + 1]
    if (
        not s.native_span(u, span)
        or len({s.player(t, u).get("life_segment_id") for t in span}) != 1
        or any(b - a > 120 for a, b in pairwise(span))
        or any(not s.continuous([t], u, allow_region=True) for t in span)
        or any(
            not s.continuous(span[:-1], v) or not s.native_span(v, span[:-1])
            for v in peers
        )
    ):
        return
    # A gap in evidence may separate two missing intervals. Never replace the
    # intervening observation or extrapolate across an explicit game boundary.
    points = [(t, *_sample(knots, stamps, min(t, stamps[-1]))) for t in span[:-1]]
    changes = {}
    # Keep isolated weak detections and the short holds that depend on them.
    # The group can support separate gaps on either side, never the detour itself.
    isolated = set()
    for t, xy, _ in points:
        p = s.player(t, u)
        ids = p.get("observation_ids", ())
        if not ids:
            continue
        if (
            len(peers) != 2
            or len(ids) != 1
            or isolated
            or p.get("position_source") != "tracked"
            or not _allowed(s, u, ids[0])
            or not valid_point(p.get("position"))
            or dist(p["position"], xy) < 12
            or _score(s.dets[ids[0]][1], u) >= 0.8
            or s.owners[ids[0]] != [u]
            or s.dets[ids[0]][1].get("named_pov_evidence")
        ):
            return
        isolated.update(ids)

    for t, xy, ids in _join(points, edge, target):
        p = s.player(t, u)
        if (
            p.get("boundary_reason")
            or p.get("identity_conflict")
            or (
                p.get("break_before")
                and p.get("method")
                not in _MISSING | {"overlap_chain_estimate", "v2_last_or_next_location"}
            )
        ):
            return
        region = p.get("position_region")
        if region:
            if (
                region.get("method") != "named_hud_and_minimap_spike"
                or region.get("player_uid") != u
                or not valid_point(region.get("center"))
                or dist(xy, region["center"]) > region.get("radius_percent", 0)
            ):
                return
            continue
        if isolated.intersection(
            [*p.get("observation_ids", ()), *p.get("support_ids", ())]
        ):
            continue
        missing = p.get("method") in _MISSING and p.get("position") is None
        prior = (
            p.get("method") == "v2_last_or_next_location"
            and p.get("position_source") == "prior_only"
        )
        if prior and (
            not valid_point(p.get("position")) or dist(p["position"], target) > 4
        ):
            return
        if (not missing and not prior) or p.get("observation_ids"):
            if p.get("position") and dist(p["position"], xy) > 5:
                return
            continue
        support = ids + anchors
        if (
            p.get("rejected_prior_id") in support
            or surface.distance_at(xy) > 1.5
            or _conflict(s, u, t, xy)
        ):
            return
        if s.index[t] + 1 < s.index[edge]:
            nxt = s.player(s.times[s.index[t] + 1], u)
            if isolated.intersection(nxt.get("support_ids", ())):
                continue
        changes[s.index[t]] = _estimate(
            p, xy, support, "hidden_teammate_estimate", 7, related=peers, hold=True
        )
    if (
        changes
        and _safe_edges(s, u, changes)
        and not carrier_conflict(
            s.raw,
            u,
            [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
        )
    ):
        return changes


def _openings(s, surface):
    for uid, start, stop in _windows(s.frames):
        if not start or s.times[start - 1] - s.times[0] > 15000:
            continue
        if s.player(s.times[start - 1], uid).get("position_source") != "group_shared":
            continue
        changes = _group_proposal(s, surface, uid, start, stop, split=True)
        if changes:
            yield (
                dict(
                    uid=uid,
                    reason="opening_group_split",
                    start=s.times[start],
                    end=s.times[stop - 1],
                    status="accepted",
                    applied_cells=len(changes),
                ),
                changes,
            )
    for team in sorted(set(s.teams.values())):
        players = [u for u in sorted(s.teams) if s.teams[u] == team]
        group = {u: info for u in players if (info := _departure(s, u))}
        if not group or len(group) > 2:
            continue
        if len(group) == 2:
            a, b = group.values()
            if abs(a[0] - b[0]) > 350 or dist(a[1], b[1]) > 4:
                continue
        for u, release in group.items():
            # Eligibility and private POV constraints belong to this player.
            paths = list(
                _paths(s, surface, u, group, [v for v in players if v not in group])
            )
            if len(paths) != 1:
                continue
            peers, path = paths[0]
            changes = _changes(s, surface, u, release, peers, path)
            if changes:
                yield (
                    dict(
                        uid=u,
                        reason="opening_separation",
                        start=s.times[min(changes)],
                        end=s.times[max(changes)],
                        peers=peers,
                        status="accepted",
                        applied_cells=len(changes),
                    ),
                    changes,
                )


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    plans = []
    for u in sorted(s.teams):
        agent = s.roster[u].get("agent")
        rivals = [
            v
            for v in s.teams
            if s.teams[v] != s.teams[u] and s.roster[v].get("agent") == agent
        ]
        if agent and len(rivals) == 1 and (plan := _mirror(s, surface, u, rivals[0])):
            plans.append(plan)
    receipt = _arbitrate(s, plans, surface=surface)
    if receipt["applied_cells"]:
        s = registered_scene(raw, routes, source, surface=surface)
    # A long chord and a release gap can share the same player. Refuse
    # overlapping proposals rather than letting iteration order select one.
    pending = list(_openings(s, surface))
    for report, changes in pending:
        if any(
            other is not changes
            and meta["uid"] == report["uid"]
            and changes.keys() & other.keys()
            for meta, other in pending
        ):
            continue
        for i, state in changes.items():
            s.frames[i]["players"][s.slots[report["uid"]]] = state
        receipt["windows"].append(report)
        receipt["applied_cells"] += len(changes)
    return receipt
