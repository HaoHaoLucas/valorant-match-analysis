"""Resolve an isolated group attribution with a same-frame partial portrait."""

from math import dist

from .trajectory_anchor_recovery import _join
from .trajectory_branch_paths import (
    _REFERENCES,
    _estimate,
    _retained_owners,
    _safe_edges,
    _safe_to_replace,
)
from .trajectory_covered_visual import registered_crops, registered_square
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_partial_opening import _match, _templates
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene
from .trajectory_team_paths import carrier_conflict, valid_point
from .trajectory_track_mirror import _clear


def _gallery(s, team, end):
    """Learn appearance only from isolated exclusive portraits in this round."""
    bank = {}
    diameter = s.raw["avatar_diameter_px"]
    stamps = sorted(s.ot, key=lambda t: abs(t - end))
    for v in team:
        rows = []
        for t in stamps:
            if not _root(s, t, v) or not _clear(s, v, [t]):
                continue
            box = s.dets[s.player(t, v)["observation_ids"][0]][1]
            if not _ordinary(box) or not box.get("center_px"):
                continue
            if any(abs(t - a) < 180 for a, _ in rows) or any(
                d is not box
                and d.get("detector_score", 0) >= 0.6
                and (
                    not d.get("center_px")
                    or dist(d["center_px"], box["center_px"]) < 0.85 * diameter
                )
                for d in s.obs[t]["detections"]
            ):
                continue
            rows.append((t, box))
            if len(rows) == 4:
                break
        if len(rows) != 4:
            return
        bank[v] = rows
    return bank


def _portraits(s, u, team, ticks):
    """Require unique independent wins on either side, including the split frame."""
    bank = _gallery(s, team, ticks[-1])
    if not bank:
        return
    samples = [t for rows in bank.values() for t, _ in rows]
    crops = registered_crops(s.src, s.src.get("media_path"), samples + ticks, 1)
    if not crops:
        return
    images = {t: image for t, (_, image) in crops.items()}
    radius = round(s.raw["avatar_diameter_px"] / 2)
    templates = _templates(bank, images, radius)
    if not templates:
        return
    hits = []
    for t in ticks:
        boxes = s.obs[t]["detections"]
        mask = [
            b["center_px"]
            for b in boxes
            if b.get("center_px") and s.owners[b["detection_id"]]
        ]
        winners = []
        for b in boxes:
            oid = b["detection_id"]
            if (
                not _ordinary(b)
                or not b.get("center_px")
                or b.get("visual_team_uid") != s.teams[u]
                or b.get("detector_score", 0) < 0.7
                or not s.replacement_center(u, oid)
                or not _allowed(s, u, oid)
            ):
                continue
            scores = _match(templates, images[t], b["center_px"], mask, radius)
            if (
                len(scores) == len(team)
                and scores[0][1] == u
                and scores[0][0] <= 35
                and scores[1][0] - scores[0][0] >= 10
            ):
                winners.append(oid)
        if len(winners) != 1:
            return
        hits.append(winners[0])
    return hits, {v: [b["detection_id"] for _, b in rows] for v, rows in bank.items()}


def _window(s, u, t):
    p = s.player(t, u)
    if (
        not p.get("break_before")
        or p.get("method") != "v2_visible_team_group"
        or len(p.get("support_ids", ())) != 1
        or p.get("boundary_reason")
        or len(p.get("observation_ids", ())) < 2
    ):
        return
    oid = p["support_ids"][0]
    if not _allowed(s, u, oid) or s.owners[oid] != [u]:
        return
    stamp, box = s.dets[oid]
    if not 300 <= t - stamp <= 1500 or not _ordinary(box) or _score(box, u) >= 0.8:
        return
    last = s.index[t] - 1
    while (
        last >= 0
        and s.player(s.times[last], u).get("method") == "unsupported_identity_prior"
    ):
        last -= 1
    if last < 0 or last == s.index[t] - 1 or t - s.times[last] > 150:
        return
    i = s.index[stamp] - 1
    while i >= 0 and s.player(s.times[i], u).get("method") == "v2_bracket":
        i -= 1
    if i < 0 or not 1000 <= stamp - s.times[i] <= 4000:
        return
    left = s.player(s.times[i], u)
    if len(left.get("observation_ids", ())) != 1 or not valid_point(
        left.get("position")
    ):
        return
    anchor = left["observation_ids"][0]
    if not _allowed(s, u, anchor) or s.owners[anchor] != [u]:
        return
    ts, d = s.dets[anchor]
    if (
        ts != s.times[i]
        or not _ordinary(d)
        or d.get("visual_team_uid") != s.teams[u]
        or _score(d, u) < 0.5
        or d.get("detector_score", 0) < 0.75
        or dist(d["center_plot"], left["position"]) > 0.1
        or dist(left["position"], box["center_plot"]) < max(15, 0.012 * (stamp - ts))
    ):
        return
    span = s.times[i : s.index[t] + 1]
    if (
        not s.native_span(u, span)
        or not s.continuous(span, u, allow_tracker_break=True)
        or not _clear(s, u, s.times[i : last + 1])
        or any(s.player(x, u).get("boundary_reason") for x in span)
    ):
        return
    return s.times[i + 1 : last + 1], anchor, oid


def _proposal(s, surface, u, t, times, anchor, root):
    team = [v for v in s.teams if s.teams[v] == s.teams[u]]
    if len(team) != 5:
        return
    ticks = [a for a in times if a in s.obs]
    if len(ticks) < 10 or times[-1] != ticks[-1]:
        return
    changed = times + [t]
    rejected = set()
    retained = set()
    for a in changed:
        p = s.player(a, u)
        if (
            not _safe_to_replace(p)
            or p.get("boundary_reason")
            or p.get("method")
            not in ("v2_bracket", "v2_track_assignment", "v2_visible_team_group")
        ):
            return
        for oid in p.get("observation_ids", ()):
            if (
                not _allowed(s, u, oid)
                or s.dets[oid][0] != a
                or not _ordinary(s.dets[oid][1])
            ):
                return
            others = set(s.owners[oid]) - {u}
            if not others:
                rejected.add(oid)
            elif (
                p.get("position_source") == "group_shared"
                and others <= set(team)
                and all(
                    s.player(a, v).get("method") == "v2_track_assignment"
                    for v in others
                )
            ):
                retained.add(oid)
            else:
                return
    if (
        any(o != root and s.dets[o][0] != t for o in rejected)
        or root not in rejected
        or len(retained) < 5
        or not _retained_owners(
            s, dict(uid=u, kind="reacquired_team_estimate", points=[]), rejected
        )
    ):
        return
    lost = retained | rejected
    touched = set(changed)
    if any(
        lost.intersection(s.player(a, u).get(key, ()))
        for a in s.times
        if a not in touched
        for key in _REFERENCES
    ):
        return
    paths = []
    for peer in team:
        if (
            peer == u
            or not s.native_span(peer, times)
            or not _root(s, t, peer)
            or not _clear(s, peer, [t])
        ):
            continue
        path = _coverage(s, surface, u, lost, times, ticks, peer)
        if path and dist(path[0][0], s.dets[anchor][1]["center_plot"]) < 3:
            paths.append((peer, path))
    if len(paths) != 1:
        return
    peer, path = paths[0]
    path = [(list(xy), list(ids)) for xy, ids in path]
    if not _join(
        s, u, [(a, xy, ids) for a, (xy, ids) in zip(times, path, strict=True)]
    ):
        return
    evidence = ticks[-3:] + [t]
    visual = _portraits(s, u, team, evidence)
    if not visual:
        return
    hits, gallery = visual
    if any(lost.intersection(ids) for ids in gallery.values()):
        return
    if any(
        not valid_point(s.player(a, peer).get("position"))
        or dist(s.dets[o][1]["center_plot"], s.player(a, peer)["position"]) > 3
        for a, o in zip(evidence, hits, strict=True)
    ):
        return
    # The isolated group frame uses only its own independent portrait. No
    # position, identity support, or interpolation crosses the tracker break.
    stop = s.dets[hits[-1]][1]["center_plot"]
    path.append((stop, [hits[-1]]))
    changes = {}
    for a, (xy, ids) in zip(changed, path, strict=True):
        old = s.player(a, u)
        if surface.distance_at(xy) > 1.5 or any(
            b.get("named_pov_evidence", {}).get("player_uid") == u
            or (
                _ordinary(b)
                and b["detection_id"] not in lost
                and b.get("visual_team_uid") == s.teams[u]
                and _score(b, u) >= 0.8
                and b.get("detector_score", 0) >= 0.6
                and dist(b["center_plot"], xy) > 5
            )
            for b in s.obs.get(a, {}).get("detections", ())
        ):
            return
        support = ids if a == t else [anchor, *hits[:-1], *ids]
        new = _estimate(
            old,
            xy,
            support,
            "reacquired_team_estimate",
            max(7, (old.get("uncertainty") or {}).get("radius_percent", 0)),
            related=[peer],
            hold=True,
        )
        drop = [o for o in old.get("observation_ids", ()) if o in rejected]
        if drop:
            new["rejected_observation_ids"] = drop
        else:
            new.pop("rejected_observation_ids", None)
        changes[s.index[a]] = new
    if not _safe_edges(s, u, changes) or carrier_conflict(
        s.raw, u, [dict(video_ms=s.times[i], replacement=p) for i, p in changes.items()]
    ):
        return
    return changes, dict(
        uid=u,
        start=times[0],
        end=t,
        foreground=peer,
        anchors=[anchor, *hits],
        gallery_ids=gallery,
        attribution_only_ids=sorted(retained),
        rejected_roots=sorted(rejected),
        reason="partial_group_portrait",
    )


def repair(raw, routes, source, *, surface):
    empty = dict(windows=[], applied_cells=0)
    if not registered_square((source or {}).get("registration")):
        return empty
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return empty
    plans = [
        plan
        for u in s.teams
        for t in s.ot
        if (w := _window(s, u, t)) and (plan := _proposal(s, surface, u, t, *w))
    ]
    if len(plans) != 1:
        return empty
    changes, window = plans[0]
    for i, p in changes.items():
        s.frames[i]["players"][s.slots[window["uid"]]] = p
    window.update(status="accepted", applied_cells=len(changes))
    return dict(windows=[window], applied_cells=len(changes))
