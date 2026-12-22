"""Trace a lost portrait along a continuously measured teammate."""

from itertools import pairwise
from math import dist

from .alignment import valid_minimap_frame
from .trajectory_branch_paths import (
    _arbitrate,
    _estimate,
    _safe_edges,
    _safe_to_replace,
)
from .trajectory_hidden_teammate import _conflict
from .trajectory_hole_paths import _center
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_group import _anchor, _foreground
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_teleport import bind_portal, teleport_agent
from .trajectory_v2 import SPEED


def _trace(s, surface, uid, span, right, *, left=None, excluded=()):
    """Follow one visible teammate. Ease into each measured edge over one second."""
    ticks = [t for t in s.ot if span[0] <= t <= span[-1]]
    if len(ticks) < 25:
        return
    diameter = s.raw["avatar_diameter_px"] * 100 / s.src["registration"]["rect"][2]
    matches = []
    for peer, team in s.teams.items():
        if peer == uid or team != s.teams[uid]:
            continue
        path = _foreground(s, surface, uid, peer, span, ticks, False)
        if not path or dist(path[-1][1], right[1]) > diameter:
            continue
        if left:
            if dist(path[0][1], left[1]) > diameter:
                continue
        else:
            if (
                not _root(s, right[0], peer)
                or dist(s.player(right[0], peer)["position"], right[1]) > diameter * 0.6
                or dist(path[0][1], path[-1][1]) < 3 * diameter
            ):
                continue
        matches.append((peer, path))
    if len(matches) != 1:
        return
    peer, path = matches[0]
    knots = [
        k
        for k in path
        if right[0] - k[0] >= 1000 and (not left or k[0] - left[0] >= 1000)
    ]
    if len(knots) < 5:
        return
    if left:
        knots.insert(0, left)
    else:
        # Only the return has two independent portraits. Fade their measured
        # separation back to zero over the local two-second occlusion context.
        observed = _center(s, surface, uid, right[0], peer, (), False)
        if not observed or dist(observed[0], right[1]) > diameter * 0.6:
            return
        delta = [x - y for x, y in zip(right[1], observed[0])]
        for i, (t, xy, ids, _) in enumerate(knots):
            weight = 1 - (right[0] - t) / 2000
            if weight > 0:
                pos = [x + weight * d for x, d in zip(xy, delta)]
                knots[i] = (t, pos, [*ids, observed[1]])
    knots.append(right)
    stamps = [k[0] for k in knots]
    points = []
    for t in span[1 if left else 0 : -1]:
        xy, ids = _sample(knots, stamps, max(t, stamps[0]))
        if (
            not valid_point(xy)
            or surface.distance_at(xy) > 1.5
            or _conflict(s, uid, t, xy, excluded)
        ):
            return
        points.append((t, xy, ids))
    return peer, points


def _opening(s, surface, uid, states):
    """A missing opening view supplies no position. Start only when the map returns."""
    a = next((i for i, p in enumerate(states) if p.get("position")), None)
    if (
        not a
        or not states[a].get("break_before")
        or valid_minimap_frame(s.raw["frames"][a - 1])
        or states[a].get("method") != "v2_last_or_next_location"
    ):
        return
    b = next(
        (
            i
            for i in range(a, len(states))
            if states[i].get("method") != "v2_last_or_next_location"
        ),
        None,
    )
    if not b or not 4000 <= s.times[b] - s.times[a] <= 12000:
        return
    span = s.times[a : b + 1]
    if (
        not s.continuous(span, uid)
        or not s.native_span(uid, span)
        or not _root(s, span[-1], uid)
    ):
        return
    p = states[b]
    right = span[-1], p["position"], p["observation_ids"]
    if any(
        not _safe_to_replace(q)
        or q.get("position_source") != "prior_only"
        or q.get("observation_ids")
        or q.get("identity_status") != "ambiguous"
        or q.get("boundary_reason")
        or q.get("support_ids") != right[2]
        or dist(q["position"], right[1]) > 0.01
        for q in states[a:b]
    ):
        return
    result = _trace(s, surface, uid, span, right)
    if not result:
        return
    peer, points = result
    changes = {
        s.index[t]: _estimate(
            s.player(t, uid),
            xy,
            [*right[2], *ids],
            "moving_group_estimate",
            8,
            related=[peer],
            hold=True,
        )
        for t, xy, ids in points
    }
    if _safe_edges(s, uid, changes) and not carrier_conflict(
        s.raw,
        uid,
        [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()],
    ):
        return changes


def _isolated(s, uid, i):
    """No nearby detection on either side of a single weak, unshared box."""
    t = s.times[i]
    ids = s.player(t, uid).get("observation_ids", ())
    if len(ids) != 1 or not _allowed(s, uid, ids[0]) or s.owners[ids[0]] != [uid]:
        return False
    stamp, det = s.dets[ids[0]]
    if (
        stamp != t
        or not _ordinary(det)
        or det.get("detector_score", 1) >= 0.8
        or _score(det, uid) >= 0.7
    ):
        return False
    neighbors = [v for v in s.ot if 0 < abs(v - t) <= 600]
    return (
        sum(v < t for v in neighbors) >= 5
        and sum(v > t for v in neighbors) >= 5
        and not any(
            valid_point(d.get("center_plot"))
            and dist(det["center_plot"], d["center_plot"]) <= 6
            for v in neighbors
            for d in s.obs[v]["detections"]
        )
    )


def _nearby_anchor(s, uid, i, step):
    """A measured overlap edge still needs independent portraits beyond the crowd."""
    t = s.times[i]
    p = s.player(t, uid)
    ids = p.get("observation_ids", ())
    if (
        len(ids) != 1
        or s.owners[ids[0]] != [uid]
        or not _allowed(s, uid, ids[0])
        or s.dets[ids[0]][0] != t
        or p.get("position_source") not in ("observed", "tracked")
    ):
        return
    det = s.dets[ids[0]][1]
    if (
        not _ordinary(det)
        or det.get("visual_team_uid") != s.teams[uid]
        or det.get("detector_score", 0) < 0.75
        or dist(det["center_plot"], p["position"]) > 0.01
    ):
        return
    if step < 0:
        # A shared center before separation supplies only location, never identity.
        # Require repeated contact with the same measured teammate used below.
        return t, p["position"], list(ids)
    roots = []
    for j in range(i, len(s.times)):
        v = s.times[j]
        if abs(v - t) > 3500:
            break
        if (
            v in s.obs
            and _root(s, v, uid)
            and dist(p["position"], s.player(v, uid)["position"]) <= 6
        ):
            roots.extend(s.player(v, uid)["observation_ids"])
            if len(roots) == 3:
                span = s.times[min(i, j) : max(i, j) + 1]
                if s.continuous(span, uid) and s.native_span(uid, span):
                    return t, p["position"], [*ids, *roots]
                return


def _detours(s, surface, uid, states):
    """Reject only unreachable returns or one unsupported flash between long gaps."""
    measured = [
        i
        for i, p in enumerate(states)
        if p.get("observation_ids") and p.get("position")
    ]
    jumps = [
        (a, b)
        for a, b in pairwise(measured)
        if dist(states[a]["position"], states[b]["position"]) >= 12
    ]
    for (a, first), (last, b) in pairwise(jumps):
        if (
            not 3000 <= s.times[b] - s.times[a] <= 12000
            or s.times[last] - s.times[first] > 2000
            or bind_portal(s.src, states[a]["position"], states[first]["position"])
            or bind_portal(s.src, states[last]["position"], states[b]["position"])
            or states[b].get("boundary_reason")
            or states[a].get("life_segment_id") != states[b].get("life_segment_id")
        ):
            continue
        span = s.times[a : b + 1]
        if not s.continuous(span[:-1], uid) or not s.native_span(uid, span):
            continue
        if states[b].get("break_before"):
            if (
                dist(states[b]["position"], states[last]["position"])
                <= SPEED * (s.times[b] - s.times[last]) + 1
                or dist(states[a]["position"], states[b]["position"]) > 10
            ):
                continue
            anchor, reason = _anchor, "unreachable_detour"
        else:
            if (
                first != last
                or min(s.times[first] - s.times[a], s.times[b] - s.times[last]) < 1500
                or not _isolated(s, uid, first)
            ):
                continue
            anchor, reason = _nearby_anchor, "isolated_detection"
        left, right = anchor(s, uid, a, -1), anchor(s, uid, b, 1)
        if not left or not right:
            continue
        roots = {
            oid
            for q in states[first : last + 1]
            for oid in q.get("observation_ids", ())
        }
        if any(
            q.get("method")
            not in (
                "v2_track_assignment",
                "v2_bracket",
                "v2_last_or_next_location",
                "v2_visible_team_group",
            )
            or q.get("boundary_reason")
            or not roots.intersection(
                q.get("observation_ids") or q.get("support_ids", ())
            )
            for q in states[a + 1 : b]
        ):
            continue
        result = _trace(s, surface, uid, span, right, left=left, excluded=roots)
        if result:
            peer, points = result
            if reason == "isolated_detection":
                approach = [v for v in s.ot if 0 < left[0] - v <= 400][-4:]
                if len(approach) < 3:
                    continue
                contact = s.times[s.index[approach[0]] : a + 1]
                if not all(
                    s.continuous(contact, v) and s.native_span(v, contact)
                    for v in (uid, peer)
                ):
                    continue
                if not all(
                    _root(s, t, peer, peer=True)
                    and s.player(t, uid).get("position_source") == "group_shared"
                    and s.player(t, uid).get("observation_ids")
                    == s.player(t, peer)["observation_ids"]
                    for t in approach
                ):
                    continue
                left[2].extend(
                    s.player(t, peer)["observation_ids"][0] for t in approach
                )
            yield dict(
                uid=uid,
                kind="reacquired_team_estimate",
                start=span[1],
                end=span[-2],
                opening=False,
                anchors=[*left[2], *right[2]],
                rejected_roots=sorted(roots),
                radius=8,
                reason=reason,
                witness=peer,
                points=points,
            )


def repair(raw, routes, source, *, surface):
    """Keep the measured return and its break, even after rejecting an impossible detour."""
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return dict(windows=[], applied_cells=0)
    openings, plans = [], []
    for uid in s.teams:
        if teleport_agent(s.roster[uid].get("agent")):
            continue
        states = [f["players"][s.slots[uid]] for f in s.frames]
        changes = _opening(s, surface, uid, states)
        if changes:
            openings.append((uid, changes))
        plans.extend(_detours(s, surface, uid, states))
    for uid, changes in openings:
        for i, p in changes.items():
            s.frames[i]["players"][s.slots[uid]] = p
    receipt = _arbitrate(s, plans, surface=surface)
    for uid, changes in openings:
        receipt["windows"].append(
            dict(
                uid=uid,
                start=s.times[min(changes)],
                end=s.times[max(changes)],
                status="accepted",
                applied_cells=len(changes),
            )
        )
        receipt["applied_cells"] += len(changes)
    return receipt
