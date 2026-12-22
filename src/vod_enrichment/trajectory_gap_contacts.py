"""Recover unclaimed landing portraits and contacts emerging from an overlap."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby, pairwise
from math import dist

from .alignment import valid_minimap_frame
from .trajectory_bracket_bends import _clean
from .trajectory_branch_paths import _estimate, _safe_edges, _safe_to_replace
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_prior_paths import _valid_region
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_teleport import bind_portal, teleport_agent

_PRIOR = "v2_last_or_next_location"


def _windows(routes):
    """Only inspect flat priors after a dropout or inferred Omen transitions."""
    frames = routes["frames"]
    members = {r["player_uid"]: r for r in routes["roster"]}
    for slot, state in enumerate(frames[0]["players"]):
        u = state["player_uid"]
        agent = teleport_agent(members[u].get("agent"))
        if agent and agent != "omen":
            continue
        for method, indices in groupby(
            range(len(frames)), lambda i: frames[i]["players"][slot].get("method")
        ):
            if method == "unsupported_identity_prior" and not agent:
                for i in indices:
                    if (
                        0 < i < len(frames) - 1
                        and frames[i]["players"][slot].get("position_region")
                        and all(
                            frames[j]["players"][slot].get("method")
                            == "hidden_teammate_estimate"
                            for j in (i - 1, i + 1)
                        )
                    ):
                        yield u, i, i + 1, "region"
                continue
            if method != _PRIOR and not (agent and method == "v2_bracket"):
                continue
            a = next(indices)
            if not a:
                continue
            start = frames[a]["players"][slot]
            continued = (
                frames[a - 1]["players"][slot].get("method")
                == "hidden_teammate_estimate"
            )
            if not agent and (
                not start.get("break_before")
                or not continued
                and valid_minimap_frame(frames[a - 1])
            ):
                continue
            end = max(indices, default=a)
            if end + 1 >= len(frames):
                continue
            duration = frames[end + 1]["video_ms"] - frames[a]["video_ms"]
            if agent:
                if (
                    220 <= duration <= 2000
                    and frames[a - 1]["players"][slot].get("method")
                    == "v2_track_assignment"
                    and (
                        method == "v2_bracket"
                        or not valid_minimap_frame(frames[end + 1])
                    )
                ):
                    yield u, a, end + 1, "landing"
            elif (
                1800 <= duration <= 6000
                and frames[end + 1]["players"][slot].get("method")
                == "v2_track_assignment"
            ):
                yield u, a, end + 1, "continued" if continued else "separation"


def _inferred(p, roots):
    return (
        _safe_to_replace(p, opening=True)
        and p.get("identity_status") == "ambiguous"
        and p.get("position_source")
        == ("prior_only" if p["method"] == _PRIOR else "interpolated")
        and not p.get("observation_ids")
        and not p.get("boundary_reason")
        and not p.get("rejected_prior_id")
        and set(p.get("support_ids", ())) == roots
    )


def _observed(s, u, t):
    p = s.player(t, u)
    ids = p.get("observation_ids", ())
    if (
        p.get("method") != "v2_track_assignment"
        or p.get("position_source") not in ("observed", "tracked")
        or len(ids) != 1
        or not _allowed(s, u, ids[0])
        or s.owners[ids[0]] != [u]
    ):
        return
    stamp, box = s.dets[ids[0]]
    if (
        stamp == t
        and _ordinary(box)
        and box.get("visual_team_uid") in (None, s.teams[u])
        and valid_point(p.get("position"))
        and dist(p["position"], box["center_plot"]) <= 0.1
    ):
        return box


def _distinct(box, u):
    return box.get("detector_score", 0) >= 0.8 and not any(
        v != u and score >= 0.25
        for v, score in box.get("visual_identity_scores", {}).items()
    )


def _landing(s, u, a, b):
    """Anchor a discontinuity at the first detector tick, without certifying a cast."""
    left, right = s.times[a - 1], s.times[b]
    old = _observed(s, u, left)
    if not old or not _distinct(old, u) or _score(old, u) < 0.7:
        return
    origin = old["center_plot"]
    past = s.ot[bisect_left(s.ot, left - 600) : bisect_right(s.ot, left)]
    anchors = [
        t
        for t in past
        if _root(s, t, u) and dist(s.player(t, u)["position"], origin) <= 1.5
    ]
    if len(anchors) < 3:
        return
    bracket = s.player(s.times[a], u)["method"] == "v2_bracket"
    roots = {old["detection_id"]}
    if bracket:
        if not _root(s, right, u) or not _observed(s, u, right):
            return
        roots.update(s.player(right, u)["observation_ids"])
    if not _clean(s, u, s.times[s.index[anchors[-3]] : b + int(bracket)]):
        return
    span = s.times[a:b]
    if not all(_inferred(s.player(t, u), roots) for t in span):
        return
    ticks = [t for t in span if t in s.obs]
    if len(ticks) < 5 or any(
        y - x > 120 for x, y in pairwise([left, *ticks, span[-1]])
    ):
        return
    marks = []
    colored = 0
    if any(
        _ordinary(d)
        and d.get("detector_score", 0) >= 0.5
        and dist(d["center_plot"], origin) < 3
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    for t in ticks:
        hits = [
            d
            for d in s.obs[t]["detections"]
            if _score(d, u) >= 0.45
            or d.get("named_pov_evidence", {}).get("player_uid") == u
        ]
        if not hits:
            break
        if len(hits) != 1:
            return
        d = hits[0]
        oid = d["detection_id"]
        if (
            not _ordinary(d)
            or not _distinct(d, u)
            or _score(d, u) < 0.8
            or d.get("visual_team_uid") not in (None, s.teams[u])
            or not _allowed(s, u, oid)
            or not s.replacement_center(u, oid)
        ):
            return
        colored += d.get("visual_team_uid") == s.teams[u]
        marks.append((t, d["center_plot"], [oid]))
    if len(marks) < 5 or colored < 2 or marks[-1][0] - marks[0][0] < 200:
        return
    # Require a second independent tick before breaking a still-plausible
    # inference. Keep the first landing mark as evidence for the transition.
    arrival = marks[1][0]
    site = marks[0][1]
    if (
        dist(origin, site) < 7
        or bind_portal(s.src, origin, site)
        or any(dist(xy, site) > 1.5 for _, xy, _ in marks)
    ):
        return
    if bracket:
        if len(marks) != len(ticks) or dist(site, s.player(right, u)["position"]) > 1.5:
            return
        marks.append(
            (
                right,
                s.player(right, u)["position"],
                s.player(right, u)["observation_ids"],
            )
        )
    elif span[-1] - marks[-1][0] > 220:
        return
    else:
        # The final fraction of a second can lose colour before a map outage.
        for t in ticks[len(marks) :]:
            boxes = s.obs[t]["detections"]
            if any(_score(d, u) >= 0.45 for d in boxes):
                return
            # A colourless tail can still show the stationary icon. Do not
            # carry a landing over its disappearance or a conflicting owner.
            near = [
                d
                for d in boxes
                if _ordinary(d)
                and d.get("detector_score", 0) >= 0.6
                and dist(d["center_plot"], site) <= 1.5
            ]
            if (
                len(near) != 1
                or not _distinct(near[0], u)
                or near[0].get("visual_team_uid") not in (None, s.teams[u])
            ):
                return
            oid = near[0]["detection_id"]
            if not _allowed(s, u, oid) or not s.replacement_center(u, oid):
                return
            marks.append((t, near[0]["center_plot"], [oid]))
    times = [r[0] for r in marks]
    changes = {}
    for t in span:
        if t < arrival:
            continue
        xy, ids = _sample(marks, times, min(t, times[-1]))
        p = _estimate(
            s.player(t, u), xy, ids, "omen_landing_estimate", 3, hold=t > times[-1]
        )
        if t == arrival:
            p["support_ids"] = list(dict.fromkeys([*marks[0][2], *p["support_ids"]]))
            p.update(
                break_before=True, boundary_reason="native_teleport_timing_unconfirmed"
            )
        changes[s.index[t]] = p
    return changes


def _separation(s, u, b, edge):
    """Trace a spare portrait backwards from a directly confirmed return."""
    t = s.times[b]
    site = edge["center_plot"]
    future = [
        z
        for z in s.ot[bisect_right(s.ot, t) : bisect_right(s.ot, t + 1000)]
        if _root(s, z, u)
    ]
    if len(future) < 3:
        return
    after = s.times[b : s.index[future[2]] + 1]
    if not _clean(s, u, after) or any(
        not valid_point(s.player(z, u).get("position"))
        or dist(s.player(z, u)["position"], site) > 1.5
        for z in after
    ):
        return
    marks = []
    for z in reversed(s.ot[bisect_left(s.ot, t - 850) : bisect_left(s.ot, t)]):
        matches = [
            d
            for d in s.obs[z]["detections"]
            if _ordinary(d)
            and d.get("visual_team_uid") == s.teams[u]
            and d.get("detector_score", 0) >= 0.65
            and _allowed(s, u, d["detection_id"])
            and s.replacement_center(u, d["detection_id"])
            and dist(d["center_plot"], site) <= 1.5
        ]
        if len(matches) != 1:
            break
        d = matches[0]
        marks.append((z, d["center_plot"], [d["detection_id"]], 1))
    marks.reverse()
    if (
        len(marks) < 5
        or not 300 <= t - marks[0][0] <= 850
        or any(y - x > 120 for x, y in pairwise([r[0] for r in marks] + [t]))
    ):
        return
    # Before separation the still-visible teammate must occupy the same site.
    # Reject competing tracks before comparing their coverage.
    first = marks[0][0]
    prior = s.ot[bisect_left(s.ot, first - 300) : bisect_left(s.ot, first)]
    peers = []
    for v, team in s.teams.items():
        if v == u or team != s.teams[u]:
            continue
        if sum(
            _root(s, z, v, peer=True)
            and dist(s.player(z, v)["position"], marks[0][1]) <= 1.4
            for z in prior
        ) >= 3 and sum(
            _root(s, z, v, peer=True)
            and 0.7 <= dist(s.player(z, v)["position"], xy) <= 3
            for z, xy, *_ in marks
        ) >= 0.7 * len(marks):
            peers.append(v)
    if len(peers) == 1:
        # During the split an overlapping crop can still look like the
        # foreground. A third identity or a persistent duplicate vetoes it.
        for z, _, ids, _ in marks:
            scores = s.dets[ids[0]][1].get("visual_identity_scores", {})
            if any(
                score >= 0.45 and player not in (u, peers[0])
                for player, score in scores.items()
            ):
                return
        if any(_score(s.dets[row[2][0]][1], peers[0]) >= 0.45 for row in marks[-3:]):
            return
        return (
            peers[0],
            marks,
            [s.player(z, u)["observation_ids"][0] for z in future[:3]],
        )


def _continuation(s, u, a, edge):
    """Resume only the previously identified companion at the same rejected prior."""
    left = s.times[a - 1]
    prior = s.player(left, u)
    candidates = prior.get("identity_candidates", ())
    if (
        prior.get("rejected_prior_id") != edge["detection_id"]
        or prior.get("identity_status") != "ambiguous"
        or prior.get("observation_ids")
        or prior.get("boundary_reason")
        or not valid_point(prior.get("position"))
        or len(candidates) != 2
        or u not in candidates
        or not _clean(s, u, [left])
        or not s.native_span(u, s.times[a - 1 : a + 1])
        or s.times[a] - left > 120
        or prior.get("life_state") != "alive"
        or s.player(s.times[a], u).get("life_state") != "alive"
        or prior.get("life_segment_id")
        != s.player(s.times[a], u).get("life_segment_id")
    ):
        return
    v = next((v for v in candidates if v != u), None)
    if (
        s.teams.get(v) != s.teams[u]
        or not _root(s, left, v, peer=True)
        or s.player(left, v)["observation_ids"][0] not in prior.get("support_ids", ())
        or dist(prior["position"], s.player(left, v)["position"]) > 1
    ):
        return
    return v


def _follow(s, surface, u, a, b, continued):
    span = s.times[a : b + 1]
    end = span[-1]
    if not _clean(s, u, span):
        return
    if continued:
        ids = s.player(end, u).get("observation_ids", ())
        if len(ids) != 1 or not _allowed(s, u, ids[0]):
            return
        stamp, edge = s.dets[ids[0]]
        if (
            stamp != end
            or not _ordinary(edge)
            or edge.get("detector_score", 0) < 0.8
            or not valid_point(s.player(end, u).get("position"))
            or dist(s.player(end, u)["position"], edge["center_plot"]) > 0.1
            or any(s.teams[v] != s.teams[u] for v in s.owners[ids[0]])
        ):
            return
    else:
        edge = _observed(s, u, end)
    if not edge or edge.get("visual_team_uid") != s.teams[u]:
        return
    site = edge["center_plot"]
    oid = edge["detection_id"]
    for t in span[:-1]:
        p = s.player(t, u)
        if not _inferred(p, {oid}) or dist(p["position"], site) > 0.1:
            return
    if continued:
        v = _continuation(s, u, a, edge)
        if not v:
            return
        marks, more = [], []
    else:
        match = _separation(s, u, b, edge)
        if not match:
            return
        v, marks, more = match
    if not _clean(s, v, s.times[a - int(continued) : b + 1]):
        return
    ticks = [t for t in span if t in s.obs]
    rows = [
        (t, c[0], [c[1]], 1)
        for t in ticks
        if _root(s, t, v, peer=True) and (c := _center(s, surface, u, t, v, (), True))
    ]
    if (
        len(rows) < 20
        or len(rows) < 0.75 * len(ticks)
        or rows[0][0] - span[0] > 120
        or any(y - x > 500 for x, y in pairwise([r[0] for r in rows] + [end]))
        or dist(rows[0][1], site) < 4
        or dist(rows[-1][1], site) > 3.5
        or bind_portal(s.src, rows[0][1], site)
    ):
        return
    if continued:
        left = s.times[a - 1]
        peer = s.player(left, v)
        path = [
            (left, peer["position"], peer["observation_ids"]),
            *[r for r in _knots(rows) if left + 150 < r[0] < end - 750],
        ]
    else:
        path = [r for r in _knots(rows) if r[0] < marks[0][0] - 150] + marks
    path.append((end, site, [oid, *more]))
    stamps = [r[0] for r in path]
    if len(path) < 8 or any(y - x > 1000 for x, y in pairwise(stamps)):
        return
    changes = {}
    for t in span[:-1]:
        xy, ids = _sample(path, stamps, max(t, stamps[0]))
        changes[s.index[t]] = _estimate(
            s.player(t, u), xy, ids, "moving_group_estimate", 8, related=[v]
        )
    return changes


def _region(s, u, a):
    """Fill one protected carrier sample only inside its independently measured region."""
    span = s.times[a - 1 : a + 2]
    before, p, after = [s.player(t, u) for t in span]
    t = span[1]
    region = p["position_region"]
    badge = s.spk.get(t)
    if not badge or any(
        region.get(k) != badge.get(k)
        for k in (
            "player_uid",
            "video_ms",
            "center",
            "radius_percent",
            "method",
            "hud_badge_score",
            "evidence_ids",
        )
    ):
        return
    group = before.get("identity_candidates", ())
    if (
        span[-1] - span[0] > 100
        or not s.native_span(u, span)
        or not all(s.continuous([z], u, allow_region=True) for z in span)
        or len({s.player(z, u).get("life_segment_id") for z in span}) != 1
        or any(s.player(z, u).get("boundary_reason") for z in span)
        or p.get("observation_ids")
        or p.get("identity_status") != "unassigned"
        or p.get("position_candidates")
        or p.get("rejected_prior_id")
        or p.get("identity_support_ids")
        or p.get("native_neighbor_ids")
        or p.get("support_ids")
        or region.get("video_ms") != t
        or len(group) < 2
        or u not in group
        or any(s.teams.get(v) != s.teams[u] for v in group)
        or any(
            q.get("identity_status") != "ambiguous"
            or not valid_point(q.get("position"))
            or q.get("observation_ids")
            or q.get("identity_candidates") != group
            for q in (before, after)
        )
    ):
        return
    common = sorted(
        set(before.get("support_ids", ())) & set(after.get("support_ids", ()))
    )
    if len(common) < 3 or not all(
        _allowed(s, u, o) and o not in s.retired_centers for o in common
    ):
        return
    fraction = (t - span[0]) / (span[-1] - span[0])
    xy = [x + (y - x) * fraction for x, y in zip(before["position"], after["position"])]
    if (
        dist(before["position"], after["position"]) > 0.7
        or not _valid_region(p, u, xy)
        or not any(
            s.dets[o][0] == t
            and _ordinary(s.dets[o][1])
            and s.dets[o][1].get("visual_team_uid") == s.teams[u]
            and any(v in group and v != u for v in s.owners.get(o, ()))
            and dist(xy, s.dets[o][1]["center_plot"]) <= 4
            for o in common
        )
    ):
        return
    ids = [*common, *region["evidence_ids"]]
    return {
        a: _estimate(
            p, xy, ids, "hidden_teammate_estimate", 7, related=group, hold=True
        )
    }


def repair(raw, routes, source, *, surface):
    result = dict(windows=[], applied_cells=0)
    if not routes.get("frames"):
        return result
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return result
    claims = defaultdict(set)
    plans = []
    for u, a, b, reason in _windows(routes):
        if reason == "landing":
            changes = _landing(s, u, a, b)
        elif reason == "region":
            changes = _region(s, u, a)
        else:
            changes = _follow(s, surface, u, a, b, reason == "continued")
        if not changes or not _safe_edges(s, u, changes):
            continue
        if any(
            surface.distance_at(p["position"]) > 1.5
            or _conflict(s, u, s.times[i], p["position"])
            for i, p in changes.items()
        ):
            continue
        if carrier_conflict(
            raw,
            u,
            [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
        ):
            continue
        free = {
            oid
            for p in changes.values()
            for oid in p["support_ids"]
            if oid in s.dets and not s.owners.get(oid)
        }
        for oid in free:
            claims[oid].add(u)
        plans.append((u, reason, changes, free))
    for u, reason, changes, free in plans:
        if any(len(claims[oid]) > 1 for oid in free):
            continue
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[u]] = p
        result["windows"].append(
            dict(
                uid=u,
                reason=reason,
                status="accepted",
                start=s.times[min(changes)],
                end=s.times[max(changes)],
                applied_cells=len(changes),
            )
        )
        result["applied_cells"] += len(changes)
    return result
