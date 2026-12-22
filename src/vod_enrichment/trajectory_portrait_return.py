"""Recover missing positions from repeated native marks next to shared portraits."""

from bisect import bisect_left, bisect_right
from copy import copy
from itertools import groupby, pairwise
from math import dist

from .alignment import valid_minimap_frame
from .trajectory_bracket_bends import _clean, _edges
from .trajectory_branch_paths import _estimate, _safe_to_replace
from .trajectory_hole_paths import _center, _knots
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_team_paths import valid_point
from .trajectory_teleport import bind_portal, teleport_agent


_PRIOR = "v2_last_or_next_location"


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


def _observed(s, u, t, *, native=False):
    p = s.player(t, u)
    ids = p.get("observation_ids", ())
    if (
        (
            p.get("method") != "v2_track_assignment"
            and not (native and p.get("method") == "native_portrait_evidence")
        )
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


def windows(routes):
    frames = routes["frames"]
    agents = {p["player_uid"]: teleport_agent(p.get("agent")) for p in routes["roster"]}
    for slot, state in enumerate(frames[0]["players"]):
        u = state["player_uid"]
        if agents[u] not in (None, "omen"):
            continue
        for method, indices in groupby(
            range(len(frames)), lambda i: frames[i]["players"][slot].get("method")
        ):
            if method not in (
                "v2_bracket",
                "v2_last_or_next_location",
                "native_teleport_occluded",
            ):
                continue
            a = next(indices)
            if a == 0:
                continue
            left = frames[a - 1]["players"][slot]
            if (
                method == "v2_bracket"
                and left.get("position_source") != "group_shared"
                and left.get("method")
                not in ("occluded_peer_prediction", "v2_track_assignment")
            ):
                continue
            b = max(indices, default=a) + 1
            if b >= len(frames):
                continue
            right = frames[b]["players"][slot]
            ms = frames[b]["video_ms"] - frames[a - 1]["video_ms"]
            if method == "native_teleport_occluded":
                if (
                    agents[u] == "omen"
                    and b - a >= 5
                    and 200 <= ms <= 600
                    and left.get("method") == "native_omen_portrait_boundary"
                    and right.get("boundary_reason")
                    == "native_teleport_timing_unconfirmed"
                ):
                    yield u, a, b, "departure"
            elif method == "v2_last_or_next_location":
                if (
                    900 <= ms <= 3000
                    and not valid_minimap_frame(frames[b])
                    and left.get("method") == "v2_track_assignment"
                    and left.get("position_source") == "tracked"
                    and left.get("identity_status") == "ambiguous"
                ):
                    yield u, a, b, "released"
            elif (
                not agents[u]
                and 1100 <= ms <= 2200
                and all(
                    q.get("method") == "v2_track_assignment"
                    and q.get("identity_status") == "assigned"
                    and q.get("position_source") == "observed"
                    and valid_point(q.get("position"))
                    for q in (left, right)
                )
                and dist(left["position"], right["position"]) >= 6
            ):
                yield u, a, b, "turn"
            elif (
                not agents[u]
                and left.get("method") == "v2_track_assignment"
                and left.get("identity_status") == "assigned"
                and 2200 <= ms <= 6500
                and (
                    right.get("method") == "occluded_peer_prediction"
                    or (
                        right.get("method") == "v2_track_assignment"
                        and right.get("identity_status") == "ambiguous"
                    )
                )
            ):
                yield u, a, b, "approach"
            elif not agents[u] and right.get("method") == "v2_track_assignment":
                if left.get("position_source") == "group_shared" and 800 <= ms <= 2600:
                    yield u, a, b, "shared"
                elif (
                    left.get("method") == "occluded_peer_prediction"
                    and left.get("occlusion_anchors") == "one_sided"
                    and 2400 <= ms <= 6500
                ):
                    yield u, a, b, "companion"


def _ticks(s, first, last):
    return s.ot[bisect_left(s.ot, first) : bisect_right(s.ot, last)]


def _top(d, u, minimum):
    score = _score(d, u)
    return score >= minimum and all(
        score > v
        for other, v in d.get("visual_identity_scores", {}).items()
        if other != u
    )


def _free(s, u, t, minimum, confidence):
    return [
        d
        for d in s.obs[t]["detections"]
        if _ordinary(d)
        and d.get("visual_team_uid") == s.teams[u]
        and d.get("detector_score", 0) >= confidence
        and _top(d, u, minimum)
        and _allowed(s, u, d["detection_id"])
        and s.replacement_center(u, d["detection_id"])
    ]


def _path(s, u, span, marks, *, related=()):
    stamps = [r[0] for r in marks]
    changes = {}
    for t in span:
        xy, ids = _sample(marks, stamps, min(t, stamps[-1]))
        changes[s.index[t]] = _estimate(
            s.player(t, u),
            xy,
            ids,
            "measured_track_estimate",
            6,
            related=related,
            hold=t > stamps[-1],
        )
    return changes


def _departure(s, u, a, b):
    """Fill the observed origin only. The intervening flight remains unknown."""
    left, right = s.times[a - 1], s.times[b]
    p = s.player(left, u)
    ids = p.get("support_ids", ())
    end = s.player(right, u)
    if (
        len(ids) != 1
        or ids[0] not in s.dets
        or p.get("position_source") != "tracked"
        or p.get("identity_status") != "assigned"
        or not valid_point(p.get("position"))
        or not end.get("break_before")
        or not _root(s, right, u)
        or not _clean(s, u, [left])
        or not _clean(s, u, s.times[a + 1 : b])
        or not s.native_span(u, s.times[a - 1 : b + 1])
        or any(
            s.player(t, u).get("break_before") or s.player(t, u).get("boundary_reason")
            for t in s.times[a:b]
        )
        or any(
            s.player(t, u).get("life_state") != "alive" for t in s.times[a - 1 : b + 1]
        )
    ):
        return
    # The native reader marks the frame after departure and the arrival as
    # barriers. Only inspect the open interval, never replace either barrier.
    events = [
        e
        for e in s.raw.get("possible_visual_relocations", ())
        if e.get("player_uid") == u
        and e.get("video_ms") == right
        and e.get("previous_video_ms") == left
    ]
    if (
        len(events) != 1
        or events[0].get("verified") is not False
        or events[0].get("source") != "native_omen_portrait_boundary"
        or events[0].get("observation_ids") != [*ids, *end["observation_ids"]]
        or len({s.player(t, u).get("life_segment_id") for t in s.times[a - 1 : b + 1]})
        != 1
    ):
        return
    # Validate both protected frames in isolation. Keep the real barriers in
    # place for all span checks, including the path that gets published.
    boundary = copy(s)
    boundary.barriers = s.barriers - {(u, s.times[a]), (u, right)}
    if not all(_clean(boundary, u, [t]) for t in (s.times[a], right)):
        return
    if any(
        e.get("player_uid") == u
        and left <= e.get("video_ms", -1) <= right
        and e is not events[0]
        for key in ("visual_relocations", "possible_visual_relocations")
        for e in s.raw.get(key, ())
    ):
        return
    origin = p["position"]
    stamp = s.dets[ids[0]][0]
    if (
        not 0 < left - stamp <= 200
        or stamp not in s.index
        or not _root(s, stamp, u)
        or s.player(stamp, u).get("life_segment_id") != p.get("life_segment_id")
        or s.player(stamp, u)["observation_ids"] != list(ids)
        or dist(origin, s.player(stamp, u)["position"]) > 0.5
        or dist(origin, end["position"]) < 7
        or bind_portal(s.src, origin, end["position"])
    ):
        return
    if not _clean(s, u, s.times[s.index[stamp] : a - 1]) or not s.native_span(
        u, s.times[s.index[stamp] : a]
    ):
        return
    candidates = []
    for t in _ticks(s, s.times[a + 1], s.times[b - 1]):
        boxes = _free(s, u, t, 0.85, 0.8)
        if len(boxes) != 1:
            return
        d = boxes[0]
        if (
            not _distinct(d, u)
            or dist(d["center_plot"], origin) > 1.5
            or any(
                box is not d and _score(box, u) >= 0.45
                for box in s.obs[t]["detections"]
            )
        ):
            return
        candidates.append((t, d["center_plot"], [d["detection_id"]]))
    if len(candidates) < 4 or any(
        y - x > 120 for x, y in pairwise([left, *[r[0] for r in candidates], right])
    ):
        return
    # The final switch may lie between detector ticks. Preserve every missing
    # frame outside the directly supported interval and the original break.
    span = s.times[s.index[candidates[0][0]] : s.index[candidates[-1][0]] + 1]
    for t in span:
        q = s.player(t, u)
        if (
            q.get("position") is not None
            or q.get("identity_status") != "unassigned"
            or any(
                q.get(field)
                for field in (
                    "observation_ids",
                    "support_ids",
                    "identity_support_ids",
                    "native_neighbor_ids",
                    "position_candidates",
                    "boundary_reason",
                    "rejected_prior_id",
                )
            )
        ):
            return
    return _path(s, u, span, candidates)


def _shared(s, u, a, b):
    """Disambiguate a shared opening with independent marks on both sides."""
    left, right = s.times[a - 1], s.times[b]
    begin = s.player(left, u)
    ids = begin.get("observation_ids", ())
    end = _observed(s, u, right)
    if (
        not end
        or end.get("visual_team_uid") != s.teams[u]
        or not _top(end, u, 0.1)
        or len(ids) != 1
        or not _allowed(s, u, ids[0])
        or len(s.owners[ids[0]]) != 2
        or not valid_point(begin.get("position"))
        or begin.get("method") != "v2_track_assignment"
        or begin.get("identity_status") != "ambiguous"
    ):
        return
    stamp, box = s.dets[ids[0]]
    site = box.get("center_plot")
    v = next((v for v in s.owners[ids[0]] if v != u), None)
    if (
        s.teams.get(v) != s.teams[u]
        or stamp != left
        or not _ordinary(box)
        or not _allowed(s, v, ids[0])
        or box.get("visual_team_uid") != s.teams[u]
        or dist(site, begin["position"]) > 0.1
        or bind_portal(s.src, site, end["center_plot"])
    ):
        return
    past = _ticks(s, left - 600, left - 1)
    after = _ticks(s, left + 1, left + 250)
    roots = [t for t in past if _root(s, t, u)]
    if (
        len(roots) < 2
        or len(past) < 2
        or len(after) < 2
        or any(
            not _root(s, t, v) or dist(s.player(t, v)["position"], site) > 1
            for t in [*past[-2:], *after[:2]]
        )
        or not _clean(s, v, s.times[s.index[past[-2]] : s.index[after[1]] + 1])
    ):
        return
    future = [
        t
        for t in _ticks(s, right + 1, right + 400)
        if (d := _observed(s, u, t))
        and _top(d, u, 0.5)
        and dist(d["center_plot"], end["center_plot"]) <= 1.5
    ]
    if len(future) < 2 or not _clean(
        s, u, s.times[s.index[roots[-2]] : s.index[future[1]] + 1]
    ):
        return
    span = s.times[a:b]
    if not all(_inferred(s.player(t, u), {ids[0], end["detection_id"]}) for t in span):
        return
    marks = []
    for t in _ticks(s, span[0], span[-1]):
        hits = _free(s, u, t, 0.2, 0.25)
        if len(hits) > 1:
            return
        if hits:
            d = hits[0]
            marks.append((t, d["center_plot"], [d["detection_id"]]))
    if (
        len(marks) < 4
        or max(_score(s.dets[r[2][0]][1], u) for r in marks) < 0.5
        or dist(marks[0][1], site) < 4
        or any(
            dist(s.player(t, u)["position"], marks[0][1])
            >= dist(s.player(t, u)["position"], site)
            for t in roots[-2:]
        )
        or any(y - x > 500 for x, y in pairwise([left, *[r[0] for r in marks], right]))
    ):
        return
    path = [
        (left, site, ids),
        *marks,
        (right, end["center_plot"], [end["detection_id"]]),
    ]
    return _path(s, u, span, path, related=[v])


def _release_peer(s, u, marks):
    """The disappearing track must move into a separately observed group."""
    first = marks[0][0]
    i = bisect_left(s.ot, first)
    if not i or first - s.ot[i - 1] > 120:
        return
    prev = s.ot[i - 1]
    eligible = []
    for v, team in s.teams.items():
        if v == u or team != s.teams[u]:
            continue
        box = _observed(s, v, prev)
        if (
            not box
            or not _top(box, u, 0.15)
            or box.get("visual_team_uid") != team
            or dist(box["center_plot"], marks[0][1]) > 1
        ):
            continue
        votes = []
        for t, xy, _ in marks:
            state = s.player(t, v)
            ids = state.get("observation_ids", ())
            peers = set(state.get("identity_candidates", ())) - {v}
            if (
                state.get("method") != "v2_visible_team_group"
                or state.get("position_source") != "group_shared"
                or box["detection_id"] not in state.get("support_ids", ())
                or len(peers) != 1
            ):
                break
            peer = next(iter(peers))
            if (
                peer == u
                or s.teams.get(peer) != team
                or not valid_point(state.get("position"))
                or not 1 <= dist(state["position"], xy) <= 5
            ):
                break
            if (
                _root(s, t, peer, peer=True)
                and s.player(t, peer)["observation_ids"][0] in ids
            ):
                votes.append(peer)
        else:
            span = s.times[s.index[prev] : s.index[marks[-1][0]] + 1]
            if (
                len(set(votes)) == 1
                and len(votes) >= 0.8 * len(marks)
                and _clean(s, v, span)
                and _clean(s, votes[0], span)
            ):
                eligible.append(v)
    if len(eligible) == 1:
        return eligible[0]


def _released(s, u, a, b):
    """Use a continuous free track up to a dropout without looking across it."""
    left = s.times[a - 1]
    old = _observed(s, u, left)
    if not old or not _top(old, u, 0.05) or old.get("visual_team_uid") != s.teams[u]:
        return
    site = old["center_plot"]
    roots = [
        t
        for t in _ticks(s, left - 600, left)
        if _root(s, t, u) and dist(s.player(t, u)["position"], site) <= 2
    ]
    if len(roots) < 3 or not _clean(s, u, s.times[s.index[roots[-3]] : b]):
        return
    span = s.times[a:b]
    if any(
        not _inferred(s.player(t, u), {old["detection_id"]})
        or dist(s.player(t, u)["position"], site) > 0.1
        for t in span
    ):
        return
    marks = []
    tail = []
    for t in reversed(_ticks(s, span[0], span[-1])):
        boxes = _free(s, u, t, 0.01, 0.8)
        if len(boxes) > 1:
            return
        if not boxes:
            if marks:
                break
            tail.append(t)
            continue
        d = boxes[0]
        marks.append((t, d["center_plot"], [d["detection_id"]]))
    marks.reverse()
    if (
        len(marks) < 8
        or marks[0][0] - left > 1400
        or span[-1] - marks[-1][0] > 180
        or marks[-1][0] - marks[0][0] < 400
        or any(y[0] - x[0] > 120 for x, y in pairwise(marks))
        or any(_score(s.dets[row[2][0]][1], u) < 0.2 for row in marks[-2:])
        or not 3 <= dist(marks[-1][1], site) <= 6
        or bind_portal(s.src, site, marks[-1][1])
    ):
        return
    v = _release_peer(s, u, marks)
    if not v:
        return
    for t in reversed(tail):
        near = [
            d
            for d in s.obs[t]["detections"]
            if _ordinary(d)
            and dist(d["center_plot"], marks[-1][1]) <= 1
            and d.get("visual_team_uid") is None
            and d.get("detector_score", 0) >= 0.7
            and max(d.get("visual_identity_scores", {}).values(), default=0) < 0.45
            and _allowed(s, u, d["detection_id"])
            and s.replacement_center(u, d["detection_id"])
        ]
        if len(near) != 1:
            return
        d = near[0]
        marks.append((t, d["center_plot"], [d["detection_id"]]))
    return _path(s, u, span, [(left, site, [old["detection_id"]]), *marks], related=[v])


def _companion(s, surface, u, a, b):
    """Continue the same measured companion through an interrupted bracket."""
    left, right = s.times[a - 1], s.times[b]
    old = s.player(left, u)
    v = old.get("predicted_peer_uid")
    end = _observed(s, u, right)
    span = s.times[a:b]
    if (
        not end
        or end.get("visual_team_uid") != s.teams[u]
        or not _top(end, u, 0.85)
        or end.get("detector_score", 0) < 0.5
        or v == u
        or s.teams.get(v) != s.teams[u]
        or not _root(s, left, v, peer=True)
        or not valid_point(old.get("position"))
        or s.player(left, v)["observation_ids"][0] not in old.get("support_ids", ())
        or dist(old["position"], s.player(left, v)["position"]) > 2
        or not _clean(s, u, [left])
        or not _clean(s, u, s.times[a : b + 1])
        or not _clean(s, v, s.times[a - 1 : b + 1])
        or not s.native_span(u, s.times[a - 1 : b + 1])
        or old["life_state"] != "alive"
        or s.player(span[0], u)["life_state"] != "alive"
        or old.get("life_segment_id") != s.player(right, u).get("life_segment_id")
        or not s.player(span[0], u).get("break_before")
        or old.get("boundary_reason")
        or bind_portal(s.src, old["position"], end["center_plot"])
    ):
        return
    ids = set(s.player(span[0], u).get("support_ids", ()))
    if (
        len(ids) != 2
        or end["detection_id"] not in ids
        or not all(_inferred(s.player(t, u), ids) for t in span)
    ):
        return
    start_id = next(iter(ids - {end["detection_id"]}))
    if start_id not in old["support_ids"] or start_id not in s.dets:
        return
    stamp = s.dets[start_id][0]
    if (
        stamp not in s.index
        or not 0 < left - stamp <= 1000
        or not _observed(s, u, stamp)
        or s.player(stamp, u)["observation_ids"] != [start_id]
        or not _clean(s, u, s.times[s.index[stamp] : a])
    ):
        return
    ticks = _ticks(s, left, right)
    rows = [
        (t, c[0], [c[1]], 1)
        for t in ticks
        if _root(s, t, v, peer=True) and (c := _center(s, surface, u, t, v, (), False))
    ]
    if (
        len(rows) < 25
        or len(rows) < 0.9 * len(ticks)
        or rows[0][0] != left
        or dist(rows[-1][1], end["center_plot"]) > 3.5
        or any(y - x > 350 for x, y in pairwise([r[0] for r in rows] + [right]))
    ):
        return
    trace = [
        (left, old["position"], rows[0][2]),
        *[r for r in _knots(rows) if left + 300 < r[0] < right - 750],
        (right, end["center_plot"], [end["detection_id"]]),
    ]
    if len(trace) < 8 or any(y[0] - x[0] > 1000 for x, y in pairwise(trace)):
        return
    changes = _path(s, u, span, trace, related=[v])
    if (
        max(
            dist(q["position"], s.player(s.times[i], u)["position"])
            for i, q in changes.items()
        )
        >= 3
    ):
        return changes


def _turn(s, u, a, b):
    left, right = s.times[a - 1], s.times[b]
    span = s.times[a:b]
    edges = _edges(s, u, a - 1, b)
    if not edges:
        return
    for t in (left, right):
        box = _observed(s, u, t)
        if not box or _score(box, u) < 0.8 or box.get("detector_score", 0) < 0.5:
            return
    ids = {edge[2][0] for edge in edges}
    if not all(_inferred(s.player(t, u), ids) for t in span):
        return
    marks = []
    ticks = _ticks(s, span[0], span[-1])
    for i, t in enumerate(ticks):
        hits = _free(s, u, t, 0.01, 0.5)
        if len(hits) > 1:
            return
        if hits:
            marks.append((i, t, hits[0]))
    if len(marks) < 3 or marks[-1][0] - marks[0][0] + 1 != len(marks):
        return
    if any(y[1] - x[1] > 120 for x, y in pairwise(marks)):
        return
    if (
        not 100 <= marks[-1][1] - marks[0][1] <= 400
        or max(marks[0][1] - left, right - marks[-1][1]) > 1000
    ):
        return
    first = marks[0][2]["center_plot"]
    for i, t, d in marks:
        xy = d["center_plot"]
        if dist(xy, first) > 0.75 or dist(xy, s.player(t, u)["position"]) < 2.5:
            return
        if any(
            v != u and score >= 0.1
            for v, score in d.get("visual_identity_scores", {}).items()
        ):
            return
        if _score(d, u) < 0.3 and (
            i in (marks[0][0], marks[-1][0]) or d["detector_score"] < 0.75
        ):
            return
    return _path(
        s,
        u,
        span,
        [
            edges[0],
            *[(t, d["center_plot"], [d["detection_id"]]) for i, t, d in marks],
            edges[1],
        ],
    )


def proposal(s, surface, u, a, b, reason):
    if reason == "turn":
        return _turn(s, u, a, b)
    if reason == "departure":
        return _departure(s, u, a, b)
    if reason == "shared":
        return _shared(s, u, a, b)
    if reason == "released":
        return _released(s, u, a, b)
    if reason == "companion":
        return _companion(s, surface, u, a, b)
