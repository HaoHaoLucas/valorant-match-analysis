"""Revisit a disputed anchor and all its dependent positions together."""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist
from statistics import median

from .alignment import valid_minimap_frame
from .trajectory_branch_paths import _arbitrate
from .trajectory_dual_paths import _candidates
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _root, _allowed, _score
from .trajectory_opening_paths import _sample
from .trajectory_reacquisition import _windows
from .trajectory_surface_evidence import _ordinary
from .trajectory_surviving_portrait import proposals
from .trajectory_sustained import registered_scene, _coverage


def _departure(s, plan):
    """A duplicate can lend its last detection to a tentative departure hold."""
    u = plan["uid"]
    if plan["reason"] != "straight_stall_and_turn" or s.roster[u]["agent"] != "yoru":
        return
    last, end = plan["last_primary"], plan["end"]
    if not 0 < end - last <= 120 or not _root(s, last, u):
        return
    oid = s.player(last, u)["observation_ids"][0]
    if oid not in plan["rejected_roots"]:
        return
    holds = s.times[s.index[last] + 1 : s.index[end] + 1]
    for t in holds:
        p = s.player(t, u)
        if (
            p.get("method") != "native_teleport_portrait_boundary"
            or p.get("observation_ids")
            or p.get("position_source") != "tracked"
            or p.get("support_ids") != [oid]
            or p.get("position") != s.player(last, u)["position"]
            or p.get("break_before")
        ):
            return
    events = [
        e
        for e in s.raw.get("possible_visual_relocations", ())
        if e.get("player_uid") == u
        and e.get("kind") == "possible_visual_relocation"
        and e.get("verified") is False
        and e.get("source") == "native_teleport_portrait_boundary"
        and e.get("previous_video_ms") == end
        and e.get("observation_ids", [])[:1] == [oid]
    ]
    if len(events) != 1:
        return
    event = events[0]
    arrival = event["video_ms"]
    if (
        arrival not in s.index
        or not 0 < arrival - end <= 1200
        or len(event["observation_ids"]) != 2
        or any(
            oid in e.get("observation_ids", ())
            for e in s.raw.get("visual_relocations", ())
        )
    ):
        return
    # Only corroborate the rival here. Never fill the occlusion, move the
    # arrival or change the original relocation record.
    matches = []
    pos = plan["points"][-1][1]
    times = s.times[s.index[end] + 1 : s.index[arrival]]
    for t in times:
        p = s.player(t, u)
        if (
            p.get("method") != "native_teleport_occluded"
            or p.get("position")
            or p.get("life_state") == "dead"
            or p.get("life_segment_id") != s.player(last, u).get("life_segment_id")
            or p.get("provenance", {}).get("human_confirmed")
            or p.get("verified_displacement")
            or p.get("verified_life_return")
            or s.tm[t].get("cut")
            or not valid_minimap_frame(s.tm[t])
            or not valid_minimap_frame(s.raw["frames"][s.index[t]])
        ):
            return
        if t not in s.obs:
            continue
        if s.obs[t].get("cut") or not valid_minimap_frame(s.obs[t]):
            return
        ds = _candidates(s, t, u)
        if any(dist(d["center_plot"], pos) > 3 for d in ds):
            return
        if len(ds) == 1 and _ordinary(ds[0]) and not s.owners[ds[0]["detection_id"]]:
            matches.append((t, ds[0]["detection_id"]))
    landing = s.player(arrival, u)
    if (
        len(matches) < 3
        or matches[-1][0] - matches[0][0] < 100
        or not landing.get("break_before")
        or landing.get("life_state") == "dead"
        or landing.get("life_segment_id") != s.player(last, u).get("life_segment_id")
        or landing.get("verified_life_return")
        or landing.get("provenance", {}).get("human_confirmed")
        or event["observation_ids"][1] not in landing.get("support_ids", ())
        or not valid_minimap_frame(s.tm[arrival])
        or not valid_minimap_frame(s.raw["frames"][s.index[arrival]])
        or s.raw["frames"][s.index[arrival]].get("cut")
        or (
            arrival in s.obs
            and (s.obs[arrival].get("cut") or not valid_minimap_frame(s.obs[arrival]))
        )
        or s.tm[arrival].get("cut")
        or landing.get("verified_displacement")
        or not landing.get("position")
        or dist(landing["position"], pos) > 3
    ):
        return
    return dict(
        plan,
        reason="surviving_turn",
        departure_holds=holds,
        anchors=[*plan["anchors"], *(oid for _, oid in matches)],
        possible_relocation=event.get("evidence_id"),
    )


def _join(s, u, points):
    """Match adjacent measured endpoints without bridging a tracker break."""
    for side, step in ((0, -1), (-1, 1)):
        i = s.index[points[side][0]] + step
        if not 0 <= i < len(s.times):
            continue
        t = s.times[i]
        p = s.player(t, u)
        if not p.get("position") or s.player(s.times[max(i, i - step)], u).get(
            "break_before"
        ):
            continue
        if not p.get("observation_ids") or dist(p["position"], points[side][1]) > 6:
            return False
        for stamp, xy, ids in points:
            weight = max(0, 1 - abs(t - stamp) / 1100)
            if weight:
                ids.extend(p["observation_ids"])
                for axis in (0, 1):
                    xy[axis] += weight * (p["position"][axis] - xy[axis])
    return True


def _repeated(s, surface, u, window):
    a, b, roots, _, site, ds = window
    if (
        len(ds) < 4
        or max(d["detector_score"] for d in ds) > 0.72
        or max(dist(site, d["center_plot"]) for d in ds) > 1
    ):
        return
    # The opening prior sometimes references the same rejected root.
    while a and roots.intersection(s.player(s.times[a - 1], u).get("support_ids", ())):
        a -= 1
    times = s.times[a : b + 1]
    if not 1600 <= times[-1] - times[0] <= 8000 or not s.continuous(
        times, u, opening=a == 0
    ):
        return
    away = []
    for t in s.ot:
        if not _root(s, t, u) or dist(s.player(t, u)["position"], site) < 12:
            continue
        for d in s.obs[t]["detections"]:
            if (
                _ordinary(d)
                and not s.owners[d["detection_id"]]
                and dist(d["center_plot"], site) < 0.9
            ):
                away.append(t)
                break
    if len(away) < 3 or away[-1] - away[0] < 120:
        return
    ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
    others = [v for v in s.teams if v != u and s.teams[v] == s.teams[u]]
    # Both members of a nearby pair may qualify as the measured path.
    # Prefer the one with more direct observations, independent of roster order.
    others.sort(key=lambda v: (-sum(_root(s, t, v, peer=True) for t in ticks), v))
    # Require a single independent cluster separate from the static site.
    offers = {}
    for v in others:
        path = _coverage(s, surface, u, roots, times, ticks, v, opening=not a)
        if not path or any(dist(xy, site) < 12 for xy, ids in path):
            continue
        for w in others:
            # The second player only corroborates the cluster. Discard a
            # short tracker restart at the edge instead of linking across it.
            if w == v:
                continue
            check = times
            for j, t in enumerate(times[1:], 1):
                if s.player(t, w).get("break_before") and times[-1] - t <= 120:
                    check = times[:j]
                    break
            if not s.continuous(check, w, opening=not a):
                continue
            distances = [
                dist(xy, q)
                for (xy, _), t in zip(path, times, strict=True)
                if t <= check[-1] and (q := s.player(t, w).get("position"))
            ]
            if (
                len(distances) < 0.9 * len(times)
                or max(distances) > 6
                or median(distances) > 5
            ):
                continue
            witnesses = []
            for t in ticks:
                if t > check[-1]:
                    break
                c = _center(s, surface, u, t, w, roots, not a)
                if c and c[1] not in path[s.index[t] - a][1]:
                    witnesses.append(c[1])
            if len(witnesses) < max(6, 0.25 * len(ticks)):
                continue
            offers.setdefault(tuple(sorted((v, w))), (v, path, witnesses))
    if len({v for v, _, _ in offers.values()}) != 1:
        return
    peers = sorted({v for pair in offers for v in pair})
    _, path, _ = next(iter(offers.values()))
    support = [oid for _, _, witnesses in offers.values() for oid in witnesses]
    points = [(t, xy, ids) for t, (xy, ids) in zip(times, path, strict=True)]
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == u
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    if not _join(s, u, points):
        return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="repeated_site",
        start=times[0],
        end=times[-1],
        opening=not a,
        anchors=support[::6],
        points=points,
        foreground=list(peers),
        rejected_roots=sorted(roots),
        radius=8,
        away_ticks=len(away),
    )


def _opponent_track(s, u, shared):
    """Only withdraw a cross-team duplicate if the other owner has its own flanks."""
    owners = {v for oid in shared for v in s.owners[oid] if v != u}
    if len(owners) != 1:
        return
    v = next(iter(owners))
    if s.teams[v] == s.teams[u]:
        return
    stamps = sorted(s.dets[oid][0] for oid in shared)
    first, last = stamps[0], stamps[-1]
    if last - first > 650:
        return
    for edge, step in ((first, -1), (last, 1)):
        i = s.index[edge]
        for j in range(i + step, len(s.times) if step > 0 else -1, step):
            t = s.times[j]
            if abs(t - edge) > 1600:
                return
            if (
                _root(s, t, v)
                and dist(s.player(t, v)["position"], s.player(edge, v)["position"]) < 6
            ):
                if not s.continuous(s.times[min(i, j) : max(i, j) + 1], v):
                    return
                break
        else:
            return
    return v if s.continuous(s.times[s.index[first] : s.index[last] + 1], v) else None


def _returning(s, surface, u):
    """A short off-route burst must not anchor an otherwise unsupported long interpolation."""
    # Work backwards from the measured return. Never cross an invalid or
    # missing cell and never move the return portrait itself.
    states = [frame["players"][s.slots[u]] for frame in s.frames]
    for is_gap, group in groupby(
        range(len(states)), key=lambda j: states[j].get("method") == "v2_bracket"
    ):
        if not is_gap:
            continue
        indices = list(group)
        start, b = indices[0] - 1, indices[-1]
        if (
            start < 0
            or b + 1 >= len(states)
            or not 3000 <= s.times[b] - s.times[start] <= 9000
        ):
            continue
        end = s.times[b + 1]
        if not _root(s, end, u):
            continue
        dest = states[b + 1]["position"]
        if (
            not states[start].get("position")
            or dist(dest, states[start]["position"]) < 15
        ):
            continue
        a = start
        while (
            a > 0
            and not states[a].get("break_before")
            and s.times[start] - s.times[a - 1] <= 1100
        ):
            a -= 1
        if (
            not a
            or not states[a].get("break_before")
            or states[a - 1].get("method") != "unsupported_identity_prior"
        ):
            continue
        times = s.times[a : b + 1]
        if not s.continuous(s.times[a : b + 2], u):
            continue
        roots = {
            oid for q in states[a : start + 1] for oid in q.get("observation_ids", ())
        }
        if len(roots) < 3 or any(
            oid not in s.dets
            or u not in s.owners[oid]
            or not _ordinary(s.dets[oid][1])
            or dist(s.dets[oid][1]["center_plot"], states[start]["position"]) > 3
            for oid in roots
        ):
            continue
        shared = [oid for oid in roots if s.owners[oid] != [u]]
        if len(shared) < 2:
            continue
        opponent = _opponent_track(s, u, shared)
        if not opponent:
            continue
        ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, end)]
        returns = [
            s.player(t, u)["observation_ids"][0]
            for t in s.ot
            if end <= t <= end + 450
            and _root(s, t, u)
            and dist(s.player(t, u)["position"], dest) < 3
            and s.continuous(s.times[b + 1 : s.index[t] + 1], u)
        ]
        if len(returns) < 4:
            continue
        # Require independent second centers near the same measured peer
        # early and late in the interpolation. Reject rival tracks.
        candidates = []
        for v in s.teams:
            if v == u or s.teams[v] != s.teams[u]:
                continue
            path = _coverage(s, surface, u, roots, s.times[a : b + 2], ticks, v)
            if not path or max(dist(pt, dest) for pt, _ in path) > 5:
                continue
            hits = []
            for t in ticks:
                if t <= s.times[start] or t >= end:
                    continue
                xy, ids = path[s.index[t] - a]
                boxes = [
                    d
                    for d in s.obs[t]["detections"]
                    if not s.owners[d["detection_id"]]
                    and _ordinary(d)
                    and _allowed(s, u, d["detection_id"])
                    and d.get("visual_team_uid") == s.teams[u]
                    and d.get("detector_score", 0) >= 0.65
                    and dist(xy, d["center_plot"]) <= 4
                    and dist(dest, d["center_plot"]) <= 5
                ]
                if len(boxes) == 1:
                    hits.append(
                        (
                            t,
                            boxes[0]["center_plot"],
                            [boxes[0]["detection_id"], *ids],
                            1,
                        )
                    )
            if (
                len(hits) >= 10
                and hits[0][0] - s.times[start] < 1600
                and hits[-1][0] - hits[0][0] >= 2500
                and end - hits[-1][0] <= 2400
            ):
                candidates.append((v, hits))
        if len(candidates) != 1:
            continue
        v, hits = candidates[0]
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == u
            or (
                d["detection_id"] not in roots
                and d.get("detector_score", 0) > 0.65
                and _score(d, u) > 0.75
                and dist(dest, d["center_plot"]) > 7
            )
            for t in ticks
            for d in s.obs[t]["detections"]
        ):
            continue
        path = _knots(hits + [(end, dest, returns[:1], 1)])
        stamps = [row[0] for row in path]
        if (
            len(path) < 0.8 * len(hits)
            or stamps[-1] != end
            or max(y - x for x, y in pairwise(stamps)) > 3400
        ):
            continue
        points = [(t, *_sample(path, stamps, max(t, stamps[0]))) for t in times]
        if _join(s, u, points):
            yield dict(
                uid=u,
                kind="reacquired_team_estimate",
                reason="short_burst",
                points=points,
                start=times[0],
                end=times[-1],
                other_owner=opponent,
                attribution_only_ids=sorted(shared),
                anchors=returns[:4],
                foreground=[v],
                rejected_roots=sorted(roots),
                radius=7,
                native_pairs=len(hits),
            )


def _opening(s, surface, u):
    """A previously verified landmark can recur before the first clean portrait."""
    index = next(
        (
            i
            for i, t in enumerate(s.times)
            if s.player(t, u).get("method") == "landmark_portrait_bracket"
        ),
        None,
    )
    if not index or not 3000 <= s.times[index] - s.times[0] <= 12000:
        return
    first = s.player(s.times[index], u)
    fixed = [
        s.dets[o][1]["center_plot"]
        for t in s.times[index:]
        if (p := s.player(t, u)).get("method") == "landmark_portrait_bracket"
        for o in p.get("rejected_observation_ids", ())
        if o in s.dets
    ]
    if len(fixed) < 8:
        return
    b = index - 1
    if not s.player(s.times[b], u).get("position"):
        # A blank video frame may separate the final measured center from
        # the landmark check. Neither borrow its support nor fill that frame.
        if b == 0 or s.times[b] in s.obs or not first.get("break_before"):
            return
        b -= 1
    if s.times[index] - s.times[b] > 120 or not first.get("position"):
        return
    times = s.times[: b + 1]
    breaks = [
        i for i, t in enumerate(times) if i and s.player(t, u).get("break_before")
    ]
    if len(breaks) > 1:
        return
    if any(
        s.tm[t].get("cut")
        or t == s.times[index]
        and (
            not valid_minimap_frame(s.tm[t])
            or not valid_minimap_frame(s.raw["frames"][s.index[t]])
        )
        or (t in s.obs and (s.obs[t].get("cut") or not valid_minimap_frame(s.obs[t])))
        or s.player(t, u).get("life_segment_id")
        != s.player(times[-1], u).get("life_segment_id")
        or s.raw["frames"][s.index[t]].get("cut")
        or (u, t) in s.barriers
        or s.player(t, u).get("verified_displacement")
        or s.player(t, u).get("verified_life_return")
        or s.player(t, u).get("life_state") == "dead"
        for t in s.times[b + 1 : index + 1]
    ):
        return
    if breaks:
        # A held copy after the final tracker break must have its own
        # measurements. It cannot borrow support from before the break.
        tail = times[breaks[0] :]
        if (
            tail[-1] - tail[0] > 150
            or not s.continuous(tail, u)
            or any(
                s.player(t, u).get("method") != "v2_last_or_next_location" for t in tail
            )
        ):
            return
    if not s.continuous(times[: breaks[0]] if breaks else times, u, opening=True):
        return
    if len({s.player(t, u).get("life_segment_id") for t in times}) != 1:
        return
    roots = {oid for t in times for oid in s.player(t, u).get("observation_ids", ())}
    if len(roots) < 10:
        return
    shared = []
    marked = 0
    for oid in roots:
        if not _allowed(s, u, oid):
            return
        t, d = s.dets[oid]
        if (
            not _ordinary(d)
            or d.get("detector_score", 0) >= 0.65
            and _score(d, u) >= 0.75
        ):
            return
        if s.owners[oid] != [u]:
            shared.append(oid)
            continue
        if sum(dist(pos, d["center_plot"]) < 1.5 for pos in fixed) >= 6:
            marked += 1
        elif d.get("detector_score", 0) > 0.5:
            return
    if marked < 0.65 * len(roots):
        return
    goal = first["position"]
    rows = []
    used = {
        oid
        for frame in s.frames
        for p in frame["players"]
        for key in (
            "observation_ids",
            "support_ids",
            "identity_support_ids",
            "native_neighbor_ids",
        )
        if not (
            key == "support_ids"
            and p["player_uid"] == u
            and p.get("method") == "landmark_portrait_bracket"
        )
        for oid in p.get(key, ())
    }
    ticks = [t for t in s.ot if t <= times[-1]]
    for t in reversed(ticks):
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == u
            for d in s.obs[t]["detections"]
        ):
            return
        dt = (rows[-1][0] if rows else s.times[index]) - t
        choices = [
            d
            for d in s.obs[t]["detections"]
            if d["detection_id"] not in used
            and _ordinary(d)
            and _allowed(s, u, d["detection_id"])
            and (
                d.get("visual_team_uid") == s.teams[u]
                or (
                    breaks
                    and t in tail
                    and d.get("visual_team_uid") is None
                    and d.get("detector_score", 0) >= 0.9
                    and dist(first["position"], d["center_plot"]) <= 1
                )
            )
            and d.get("detector_score", 0) >= 0.60
            and dist(goal, d["center_plot"]) <= 1.6 + 0.006 * dt
            and surface.distance_at(d["center_plot"]) <= 1.5
        ]
        if len(choices) > 1:
            return
        if not choices:
            continue
        d = choices[0]
        goal = d["center_plot"]
        rows.append((t, goal, [d["detection_id"]], d["detector_score"]))
    rows.reverse()
    if len(rows) < 0.75 * len(ticks) or median(r[3] for r in rows) < 0.87:
        return
    points = []
    for segment in [times[: breaks[0]], tail] if breaks else [times]:
        local = [r for r in rows if segment[0] <= r[0] <= segment[-1]]
        path = _knots(local)
        stamps = [r[0] for r in path]
        if (
            not path
            or stamps[0] - segment[0] > 200
            or segment[-1] - stamps[-1] > 200
            or any(q - p > 900 for p, q in pairwise(stamps))
        ):
            return
        if len(path) == 1:
            if segment[-1] - segment[0] > 150:
                return
            points.extend((t, path[0][1], path[0][2]) for t in segment)
        else:
            points.extend(
                (t, *_sample(path, stamps, min(stamps[-1], max(stamps[0], t))))
                for t in segment
            )
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="recurring_landmark",
        points=points,
        start=times[0],
        end=times[-1],
        anchors=[],
        rejected_roots=sorted(roots),
        attribution_only_ids=sorted(shared),
        radius=7,
        opening=True,
        native_pairs=len(rows),
    )


def _plans(s, surface):
    for plan in proposals(s):
        offer = _departure(s, plan)
        if offer:
            yield offer
    for u in s.teams:
        opening = _opening(s, surface, u)
        if opening:
            yield opening
        yield from _returning(s, surface, u)
        for window in _windows(s, u):
            offer = _repeated(s, surface, u, window)
            if offer:
                yield offer


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_plans(s, surface)), surface=surface)
