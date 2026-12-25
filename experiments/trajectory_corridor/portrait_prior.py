"""Follow repeated free portrait detections when a stale or future prior dominates.

The two directions share the same team, visibility, ownership and motion checks.
The nearby teammate only corroborates the path. No identity is reassigned.
"""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point

from . import portal_return
from .false_portrait import _free
from .fast_contact import _owned
from .mirrored_brackets import _observed
from .physical_paths import _repair
from .recovery_guards import portrait_evidence
from .surface_companion import _identity_vote
from .weak_observation import _fill, _grid


def _spans(rows, times, u):
    def prior(i):
        return rows[i][u].get("method") == "v2_last_or_next_location"

    for match, group in groupby(range(len(rows)), prior):
        if not match:
            continue
        run = list(group)
        a, b = run[0] - 1, run[-1] + 1
        if a < 0 or b >= len(rows) or not 1500 <= times[b] - times[a] <= 5500:
            continue
        left, right = rows[a][u], rows[b][u]
        if not _observed(right):
            continue
        future = (
            left.get("method") == "expired_observer_prior"
            and rows[a + 1][u].get("break_before")
            and not right.get("break_before")
            and not right.get("boundary_reason")
        )
        if not future and not (
            _observed(left)
            and right.get("boundary_reason") == "unsupported_prior_reacquisition"
            and right.get("break_before")
            and dist(left["position"], right["position"]) >= 20
        ):
            continue
        anchor = right if future else left
        if all(
            rows[i][u].get("identity_status") == "ambiguous"
            and not rows[i][u].get("observation_ids")
            and rows[i][u].get("position_source") == "prior_only"
            and rows[i][u].get("position") == anchor["position"]
            and not rows[i][u].get("boundary_reason")
            and (i == a + 1 and future or not rows[i][u].get("break_before"))
            for i in run
        ):
            yield future, a, b


def _off_surface_end(fs, rows, times, ev, surface, u, b):
    """Identify a short off-map track dominated by the opposite team color."""
    marker = rows[b][u]["position"]
    opponents = set(ev.teams.values()) - {None, ev.teams[u]}
    wrong = 0
    for i in range(b, len(fs)):
        if times[i] - times[b] > 750:
            return
        p = rows[i][u]
        if not valid_minimap_frame(fs[i]):
            if wrong >= 3:
                return i - 1
            return
        if (
            not valid_point(p.get("position"))
            or dist(marker, p["position"]) > 1
            or surface.distance_at(p["position"]) <= 1
        ):
            return
        if i > b and (p.get("break_before") or p.get("boundary_reason")):
            return
        if not _observed(p):
            if p.get("method") not in (
                "v2_last_or_next_location",
                "v2_bracket",
            ) or p.get("observation_ids"):
                return
            continue
        oid = p["observation_ids"][0]
        d = ev.detection(times[i], oid)
        if (
            not d
            or not _ordinary(d)
            or len(p["observation_ids"]) != 1
            or any(
                oid in q.get("observation_ids", ())
                for v, q in rows[i].items()
                if v != u
            )
            or d.get("visual_team_uid") == ev.teams[u]
            or not 0 < d.get("detector_score", 0) <= 0.65
            or d.get("center_plot") != p["position"]
        ):
            return
        wrong += d.get("visual_team_uid") in opponents


def _support(raw, rows, times, ticks, ev, surface, u, start, end):
    """Every native assignment must match a unique eligible vote exactly."""
    votes = []
    boxes = {}
    assigned = {}
    for i in range(start, end + 1):
        players = raw["frames"][i]["players"]
        p = next(q for q in players if q["player_uid"] == u)
        own = p.get("observation_ids", ())
        if (
            own
            or p.get("position") is not None
            or p.get("identity_status") == "assigned"
        ):
            if (
                len(own) != 1
                or p.get("identity_status") != "assigned"
                or p.get("position_source") != "observed"
                or not valid_point(p.get("position"))
            ):
                return
            assigned[i] = p["position"]
        if times[i] not in ticks:
            if i in assigned:
                return
            continue
        boxes[i] = []
        others = [q for q in players if q is not p]
        vote = None
        for d in ticks[times[i]]:
            if not _free(d, rows[i], others):
                continue
            score = _identity_vote(d, u)
            pos = d.get("center_plot")
            if (
                d.get("visual_team_uid") != ev.teams[u]
                or not _ordinary(d)
                or not ev.allows(times[i], d["detection_id"], u)
                or not valid_point(pos)
                or surface.distance_at(pos) > 0.55
                or not 0.35 <= d.get("detector_score", 0) <= 1
            ):
                if (
                    score >= 0.08
                    and d.get("visual_team_uid") == ev.teams[u]
                    and not ev.allows(times[i], d["detection_id"], u)
                ) or (score >= 0.5 and d.get("visual_team_uid") in (None, ev.teams[u])):
                    return
                continue
            boxes[i].append(pos)
            if score >= 0.08:
                if vote is not None:
                    return
                vote = d["detection_id"]
                votes.append((i, pos, score))
        if i in assigned and (
            vote is None
            or vote != own[0]
            or votes[-1][1] != p["position"]
            or votes[-1][2] < 0.8
        ):
            return
    if (
        len(votes) >= 7
        and sum(s >= 0.15 for _, _, s in votes) >= 4
        and all(times[j] - times[i] <= 2500 for (i, *_), (j, *_) in pairwise(votes))
    ):
        return votes, boxes, assigned


def _direct(raw, rows, times, ev, u, i):
    d = portal_return._owned(rows[i], times[i], u, ev)
    if not d or not _ordinary(d) or d.get("center_plot") != rows[i][u]["position"]:
        return
    for p in raw["frames"][i]["players"]:
        ids = p.get("observation_ids", ())
        if p["player_uid"] == u:
            if (ids or p.get("position") is not None) and (
                ids != [d["detection_id"]] or p.get("position") != d["center_plot"]
            ):
                return
        elif d["detection_id"] in ids:
            return
    return d


def _confirm(raw, rows, times, u, b, ev):
    count = 0
    for i in range(b + 1, len(rows)):
        if (
            times[i] - times[b] > 500
            or rows[i][u].get("break_before")
            or rows[i][u].get("boundary_reason")
        ):
            return
        if not _observed(rows[i][u]):
            continue
        witness = _direct(raw, rows, times, ev, u, i)
        if not witness or dist(witness["center_plot"], rows[b][u]["position"]) > 3:
            return
        count += _identity_vote(witness, u) >= 0.7
        if count >= 2:
            return i


def _guide(rows, times, ev, u, votes, first, fin):
    guides = []
    for g, team in ev.teams.items():
        if g == u or team != ev.teams[u]:
            continue
        if any(
            not valid_point(rows[i][g].get("position"))
            or rows[i][g].get("break_before")
            or rows[i][g].get("boundary_reason")
            for i in range(first, fin + 1)
        ):
            continue
        if any(dist(pos, rows[i][g]["position"]) > 5 for i, pos, _ in votes):
            continue
        seen = [i for i in range(first, fin + 1) if _owned(ev, rows[i], times[i], g)]
        if len(seen) >= 8 and all(
            times[j] - times[i] <= 500 for i, j in pairwise([first, *seen, fin])
        ):
            guides.append(g)
    if len(guides) == 1:
        return guides[0]


def _tail(rows, times, boxes, guide, b, end):
    """A short color-only suffix needs unique free boxes near the companion."""
    tail = []
    for i in range(b, end + 1):
        neighbors = [
            p for p in boxes.get(i, ()) if dist(rows[i][guide]["position"], p) <= 3.5
        ]
        if len(neighbors) > 1:
            return
        if neighbors:
            tail.append((i, neighbors[0], 0))
    if len(tail) < 3 or times[end] - times[tail[-1][0]] > 250:
        return
    if tail[-1][0] < end:
        tail.append((end, tail[-1][1], 0))
    return tail


def _carry(raw, fs, rows, times, ticks, ev, surface, u, future, a, b):
    anchor = b if future else a
    d = _direct(raw, rows, times, ev, u, anchor)
    if not d or _identity_vote(d, u) < 0.6:
        return
    if future:
        # Earlier unassigned ticks may confirm a path into the prior. Their
        # positions remain available to the existing missing-tick review.
        start = a
        while (
            start
            and times[a] - times[start - 1] <= 400
            and rows[start - 1][u].get("method") == "expired_observer_prior"
        ):
            start -= 1
        end = b - 1
        last = _confirm(raw, rows, times, u, b, ev)
    else:
        start = a + 1
        last = end = _off_surface_end(fs, rows, times, ev, surface, u, b)
    if last is None or portal_return._blocked(
        raw, fs, rows, times, {u}, u, min(start, a), last, a + 1, end + 1
    ):
        return
    support = _support(raw, rows, times, ticks, ev, surface, u, start, end)
    if not support:
        return
    votes, boxes, assigned = support
    endpoint = (anchor, d["center_plot"], _identity_vote(d, u))
    if future:
        if (
            votes[0][0] > a
            or times[b] - times[votes[-1][0]] > 200
            or dist(votes[0][1], endpoint[1]) < 10
        ):
            return
        votes.append(endpoint)
    else:
        if (
            not assigned
            or times[end] - times[max(assigned)] > 1200
            or votes[-1][0] >= b
        ):
            return
        votes.insert(0, endpoint)
    first = votes[0][0]
    fin = max(end, b)
    guide = _guide(rows, times, ev, u, votes, first, fin)
    if not guide or portal_return._blocked(
        raw, fs, rows, times, {u, guide}, u, first, last, a + 1, end + 1
    ):
        return
    if not future:
        tail = _tail(rows, times, boxes, guide, b, end)
        if not tail:
            return
        votes.extend(tail)
    # Fill between the target detections, then veto bridges crossing walls or
    # moving a measured native anchor. A companion never supplies coordinates.
    path = _fill(votes, times)
    clean = _repair(surface, times[first : fin + 1], list(path.values()))
    if not clean:
        return
    xy = clean[0]
    if any(dist(xy[i - first], p) > 0.5 for i, p, _ in votes) or any(
        i >= first and xy[i - first] != p for i, p in assigned.items()
    ):
        return
    if any(
        dist(xy[i - first], rows[i][guide]["position"]) > 5
        for i in range(first, fin + 1)
    ):
        return
    near = [
        i
        for i, ds in boxes.items()
        if i >= first and any(dist(xy[i - first], p) <= 2 for p in ds)
    ]
    if len(near) < 0.60 * len(boxes) or any(
        times[j] - times[i] > 750 for i, j in pairwise([first, *near, fin])
    ):
        return
    points = [
        dict(video_ms=times[i], position=list(xy[i - first]))
        for i in range(a + 1, end + 1)
    ]
    if future:
        points[0]["break_before"] = True
    return dict(
        player_uid=u,
        guide=guide,
        reason="future_free_track" if future else "stale_decoy_track",
        start_ms=times[a + 1],
        end_ms=times[end],
        points=points,
        measured_ticks=len(near),
    )


def proposals(raw, route, source):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
        or not route["frames"]
    ):
        return []
    roster, rows, times, obs, _ = _grid(raw, route, source)
    results = []
    ev = None
    for u, p in roster.items():
        if not p.get("team_uid") or not p.get("agent"):
            continue
        for future, a, b in _spans(rows, times, u):
            if ev is None:
                ev = portrait_evidence(raw)
                ticks = {
                    t["video_ms"]: t["detections"]
                    for t in obs
                    if valid_minimap_frame(t)
                }
                sf = load(source, route["frames"])
                if sf is None:
                    return []
            w = _carry(
                raw, route["frames"], rows, times, ticks, ev, sf, u, future, a, b
            )
            if w:
                results.append(w)
    return results
