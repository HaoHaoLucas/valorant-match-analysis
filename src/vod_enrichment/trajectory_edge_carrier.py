"""Optional edge plan for one false root in a verified carrier occlusion."""

from bisect import bisect_left
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_carrier_visual import Search, confirmed
from .trajectory_badge_paths import verified_badges
from .trajectory_edge_sites import reaches_surface
from .trajectory_observer_index import _allowed
from .trajectory_surface_evidence import _ordinary, _protected
from .trajectory_team_paths import valid_point
from .trajectory_v2 import SPEED


def _near_carrier(scene, uid, a, b, diameter):
    """Require an independent, uninterrupted claim for one other teammate."""
    badges = verified_badges(scene.raw, scene.timeline, uid, a, b)
    if not badges:
        return None
    peer = badges[0][1]["player_uid"]
    if peer == uid:
        return None
    for t, mark in badges:
        p = scene.player(t, peer)
        if (
            p.get("life_state") != "alive"
            or not valid_point(p.get("position"))
            or dist(p["position"], mark["center"]) > diameter
        ):
            return None
    return peer, [t for t, _ in badges]


def _blocked(scene, i, uid):
    # The observer route may have a different player order from a saved capture.
    matches = [p for p in scene.raw["frames"][i]["players"] if p["player_uid"] == uid]
    return len(matches) != 1 or _protected(matches[0])


def carrier_track(scene, peer, a, b, ticks):
    start, end = scene.times[a], scene.times[b]
    track = [(t, d["detection_id"]) for t in ticks if (d := confirmed(scene, t, peer))]
    if (
        not track
        or len(track) < 0.90 * len(ticks)
        or track[0][0] - start > 180
        or end - track[-1][0] > 180
        or any(v[0] - u[0] > 250 for u, v in pairwise(track))
        or not scene.continuous(scene.times[a : b + 1], peer)
    ):
        return []
    first, oid = track[0]
    for i in range(a, b + 1):
        t = scene.times[i]
        p = scene.player(t, peer)
        prefix = (
            0 < first - t <= 100
            and p.get("position_source") == "prior_only"
            and p.get("support_ids") == [oid]
            and p.get("position") == scene.player(first, peer)["position"]
        )
        if (
            not p.get("position")
            or _protected(p)
            or _blocked(scene, i, peer)
            or not prefix
            and p.get("position_source") not in ("observed", "tracked", "interpolated")
        ):
            return []
    return track


def detached_plan(scene, island, a, b, surface, diameter, stats, read, references):
    """Only a complete, isolated interval with no position at either join."""
    uid, (root,) = island.uid, island.roots
    start, end = scene.times[a], scene.times[b]
    if (
        not 1400 <= end - start <= 5000
        or not scene.player(start, uid).get("break_before")
        or surface.distance_at(scene.dets[root][1]["center_plot"]) < 1
        or not scene.continuous(scene.times[a : b + 1], uid)
        or any(
            _blocked(scene, i, uid)
            or scene.player(scene.times[i], uid).get("method")
            not in ("v2_last_or_next_location", "v2_track_assignment")
            for i in range(a, b + 1)
        )
    ):
        return None
    ticks = [t for t in scene.ot if start <= t <= end]
    if not ticks or any(v - u > 150 for u, v in pairwise(ticks)):
        return None
    link = _near_carrier(scene, uid, a, b, diameter)
    if not link:
        return None
    peer, badges = link
    track = carrier_track(scene, peer, a, b, ticks)
    if not track:
        stats["unstable_carrier"] += 1
        return None
    site = dict(
        uid=uid,
        root=root,
        start=start,
        end=end,
        carrier=peer,
        badges=badges,
        track=track,
    )
    stats["carrier_windows"] += 1
    plan = propose(scene, site, surface, stats, read)
    if not plan:
        return None
    # A box may already justify another state without directly owning it.
    anchors = {h["anchor"] for h in plan["witnesses"] if h["middle"]}
    if any(
        anchors.intersection(p.get(key, ()))
        for f in scene.frames
        for p in f["players"]
        for key in references
    ):
        stats["reserved_carrier_witness"] += 1
        return None
    stats["proposed"] += 1
    return plan


def brackets(search, rows, peer):
    """Require two exposed bursts plus an independent free box in between."""
    groups = []
    for h in rows:
        if not h["hard"] or h["peer"] != peer:
            continue
        if groups and groups[-1][-1]["t"] == h["t"]:
            if dist(h["pos"], groups[-1][-1]["pos"]) > search.D / 2:
                return
            continue
        if not groups or h["t"] - groups[-1][-1]["t"] > 160:
            groups.append([])
        groups[-1].append(h)
    pairs = [g for g in groups if len(g) >= 5 and g[-1]["t"] - g[0]["t"] >= 350]
    if len(pairs) != 2:
        return
    first, last = pairs
    if first[0]["t"] - search.start > 150 or search.end - last[-1]["t"] > 150:
        return
    for g in pairs:
        if (
            sum(h["core"] >= 8 for h in g) < 3
            or not any(h["near"] for h in g)
            or median(h["fit"] for h in g) < 0.75
        ):
            return
    mid = [
        h
        for h in rows
        if h["peer"] == peer and h["middle"] and first[-1]["t"] < h["t"] < last[0]["t"]
    ]
    if not mid:
        return
    path = first + mid + last
    for a, b in pairwise(path):
        dt = b["t"] - a["t"]
        if (
            not 0 < dt <= 1500
            or dist(a["pos"], b["pos"]) > SPEED * dt
            or dt > 160
            and not (a["middle"] or b["middle"])
        ):
            return
    return path


def interpolate(s, peer, path, t):
    """Interpolate observed relative offsets instead of copying any peer center."""
    i = bisect_left([h["t"] for h in path], t)
    if not i:
        return path[0]["pos"]
    a, b = (path[-3], path[-1]) if i == len(path) else (path[i - 1], path[i])
    span = b["t"] - a["t"]

    def mix(x, y):
        return [u + (v - u) * ((t - a["t"]) / span) for u, v in zip(x, y)]

    xy = mix(a["pos"], b["pos"])
    if span > 200:
        ref = mix(
            s.player(a["t"], peer)["position"], s.player(b["t"], peer)["position"]
        )
        xy = [x + y - z for x, y, z in zip(xy, s.player(t, peer)["position"], ref)]
    return xy


def propose(s, site, surface, stats, read=None):
    search = Search(s, site, read)

    def reject(key):
        stats[key] += 1

    if not search.bank:
        return reject("missing_gallery")
    uid, peer, root = site["uid"], site["carrier"], site["root"]
    old = search.original(root)
    if not old or max(old["rim"]) > 5 or old["mae"] < 45 or old["fit"] >= 0.30:
        return reject("original_not_refuted")
    hits = [row for t in search.ticks for row in search.at(t)]
    path = brackets(search, hits, peer)
    if not path:
        return reject("weak_exposure")
    used = {h["t"] for h in path}
    extra = []
    for t in search.ticks:
        xy = interpolate(s, peer, path, t)
        if any(
            h["t"] == t and h["hard"] and dist(xy, h["pos"]) > search.D for h in hits
        ):
            return reject("competing_portrait")
        for d in s.obs[t]["detections"]:
            if (
                d["detection_id"] != root
                and d.get("visual_team_uid") == search.team
                and d["detector_score"] >= 0.60
                and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.75
                and _ordinary(d)
                and dist(d["center_plot"], xy) > search.D
            ):
                return reject("competing_detection")
        if t in used:
            continue
        n, fit, sd, err = search.core_at(t, xy)
        if n >= 15:
            if fit < 0.2 and err > 40:
                return reject("visual_contradiction")
            if fit > 0.55 and sd >= 25:
                extra.append(t)
    if len(extra) < 3:
        return reject("no_unused_evidence")
    pts = []
    radius = max(8.0, 2 * search.D)
    middle = [h["anchor"] for h in path if h["middle"]]
    for t in s.times[s.index[search.start] : s.index[search.end] + 1]:
        xy = interpolate(s, peer, path, t)
        if (
            not reaches_surface(xy, surface)
            or dist(xy, s.player(t, peer)["position"]) > search.D
            or dist(xy, s.dets[root][1]["center_plot"]) < 3 * search.D
            or pts
            and dist(xy, pts[-1][1]) > SPEED * (t - pts[-1][0]) + 1e-6
        ):
            return reject("surface_or_motion")
        ref = min(site["track"], key=lambda v: abs(v[0] - t))[1]
        if not _allowed(s, uid, ref):
            return reject("peer_exclusion")
        radius = max(radius, 1 + SPEED * min(abs(t - h["t"]) for h in path))
        pts.append((t, xy, [ref, *middle]))
    return dict(
        uid=uid,
        kind="masked_carrier_relative_estimate",
        exposure_ms=[path[0]["t"], path[-1]["t"]],
        start=search.start,
        end=search.end,
        radius=radius,
        points=pts,
        rejected_roots=[root],
        anchors=search.bank[uid][2],
        carrier_uid=peer,
        badge_pts=site["badges"],
        witnesses=path,
        unfitted=extra,
        old=old,
    )
