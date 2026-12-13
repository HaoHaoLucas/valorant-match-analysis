"""Replace a recurrent map symbol only with independently witnessed motion."""

from collections import Counter
from itertools import pairwise
from math import dist
from statistics import median

from .trajectory_carrier_visual import Search
from .trajectory_covered_visual import eligible
from .trajectory_edge_sites import reaches_surface
from .trajectory_map_holes import map_hole_windows
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_opening_paths import _sample
from .trajectory_residual_portraits import excluded, visible_witnesses
from .trajectory_surface_evidence import _ordinary, _protected
from .trajectory_v2 import SPEED


def _center(scene, surface, uid, t, peer, blocked, opening):
    """Use original same-side centers, never a secondary position estimate."""
    state = scene.player(t, peer)
    ids = state.get("observation_ids", ())
    if len(ids) != 1 or ids[0] in blocked:
        return
    if _protected(state) and not (
        opening
        and state.get("life_state") == "unknown"
        and state.get("conditional_alive") is True
        and _root(scene, t, peer, peer=True)
    ):
        return
    oid = ids[0]
    if not _allowed(scene, uid, oid) or not _allowed(scene, peer, oid):
        return
    stamp, box = scene.dets[oid]
    if (
        stamp == t
        and _ordinary(box)
        and box.get("detector_score", 0) >= 0.50
        and box.get("visual_team_uid") == scene.teams[uid]
        and reaches_surface(box["center_plot"], surface)
        and peer in scene.owners[oid]
        and all(scene.teams[v] == scene.teams[uid] for v in scene.owners[oid])
    ):
        return box["center_plot"], oid


def _middle(positions):
    return [median(p[axis] for p in positions) for axis in (0, 1)]


def _knots(rows):
    """Smooth at native detector times and preserve each contributing ID."""
    path = []
    for t, _, _, count in rows:
        near = [r for r in rows if abs(r[0] - t) <= 125]
        center = _middle([r[1] for r in near])
        if path and dist(path[-1][1], center) > (t - path[-1][0]) * SPEED:
            continue
        ids = list(dict.fromkeys(oid for row in near for oid in row[2]))
        path.append((t, center, ids, count))
    return path


def _track(search, times, surface, blocked, hits):
    scene, uid = search.s, search.uid
    opening = times[0] == scene.times[0]
    peers = sorted({r["peer"] for r in hits})
    # A second foreground may die before the interval ends. Never follow
    # it after death or across a discontinuity in the visible portion.
    for peer in peers:
        alive = []
        for t in times:
            if scene.player(t, peer).get("life_state") == "dead":
                break
            alive.append(t)
        if (
            not alive
            or not scene.continuous(alive, peer, opening=opening)
            or any(
                scene.player(t, peer).get("life_state") != "dead"
                for t in times[len(alive) :]
            )
        ):
            return []
    visible = {r["t"]: r for r in hits}
    rows, direct = [], Counter()
    for t in search.ticks:
        evidence = {
            peer: box
            for peer in peers
            if (box := _center(scene, surface, uid, t, peer, blocked, opening))
        }
        if not evidence:
            continue
        center = _middle([p for p, _ in evidence.values()])
        if any(dist(center, p) > search.D for p, _ in evidence.values()):
            continue
        ids = list(dict.fromkeys(oid for _, oid in evidence.values()))
        direct.update(peer for peer in evidence if _root(scene, t, peer, peer=True))
        h = visible.get(t)
        if h and h["front"]["id"] in ids:
            center = h["pos"]
        rows.append((t, center, ids, len(ids)))
    if any(direct[p] < 5 for p in peers):
        return []
    return _knots(rows)


def _refuted(search, times):
    """Preserve any convincing original portrait, including replay-generated ones."""
    marked = 0
    for t in times:
        old = search.s.player(t, search.uid)
        if not old.get("observation_ids"):
            continue
        seen = search.original_at(t, old["position"])
        if (
            not seen
            or seen["fit"] >= 0.75
            or (seen["fit"] >= 0.60 and seen["mae"] <= 26)
        ):
            return False
        if max(seen["rim"]) > 5:
            marked += 1
            if marked >= 2 or seen["fit"] >= 0.45:
                return False
    return True


def _rival(search, surface, window, points):
    """A competing on-map detection outweighs motion inferred from neighbors."""
    scene, uid = search.s, search.uid
    for t, point, _ in points:
        if t not in scene.obs:
            continue
        for box in scene.obs[t]["detections"]:
            if box.get("named_pov_evidence", {}).get("player_uid") == uid:
                return True
            if (
                box["detection_id"] not in window.roots
                and _ordinary(box)
                and box.get("visual_team_uid") == search.team
                and _allowed(scene, uid, box["detection_id"])
                and _score(box, uid) >= 0.65
                and box.get("detector_score", 0) >= 0.60
                and reaches_surface(box["center_plot"], surface)
                and dist(box["center_plot"], point) > 1.4 * search.D
            ):
                return True
    return False


def _return_nearby(search, point, surface, blocked):
    """Check a subsequent independent observation without extending the path."""
    scene, uid = search.s, search.uid
    for t in scene.ot:
        if not search.end < t <= search.end + 500:
            continue
        if _root(scene, t, uid):
            state = scene.player(t, uid)
            return (
                not _protected(state)
                and state["observation_ids"][0] not in blocked
                and reaches_surface(state["position"], surface)
                and dist(state["position"], point) <= search.D
            )
    return False


def _proposal(search, window, times, surface, blocked, exposures):
    hits = sorted([r for w in exposures for r in w["witnesses"]], key=lambda r: r["t"])
    visible = {h["t"] for h in hits}
    if len(visible) < 5:
        return
    path = _track(search, times, surface, blocked, hits)
    pts = [r[0] for r in path]
    if (
        len(pts) < 2
        or len(pts) < 0.80 * len(search.ticks)
        or pts[0] - times[0] > 250
        or times[-1] - pts[-1] > 250
        or any(b - a > 300 for a, b in pairwise(pts))
    ):
        return
    span = times[-1] - times[0]
    peers = sorted({r["peer"] for r in hits})
    if span > 8000 and not _return_nearby(search, path[-1][1], surface, blocked):
        return
    if span > 10000:
        if len(peers) < 2 or sum(r[3] > 1 for r in path) < 0.20 * len(pts):
            return
    elif len(visible) < 0.10 * len(search.ticks):
        return
    points = [(t, *_sample(path, pts, min(max(pts[0], t), pts[-1]))) for t in times]
    positions = {t: xy for t, xy, _ in points}
    if (
        any(not reaches_surface(xy, surface) for xy in positions.values())
        or any(dist(positions[r["t"]], r["pos"]) > search.D for r in hits)
        or _rival(search, surface, window, points)
    ):
        return
    # Keep the full visual proof in the window, with a compact subset of the
    # independent portrait references attached to each estimated point.
    anchors = search.bank[window.uid][2]
    return dict(
        uid=window.uid,
        kind="map_hole_team_estimate",
        points=points,
        start=times[0],
        end=times[-1],
        opening=window.start == 0,
        center=window.center,
        contradictions=window.contradictions,
        rejected_roots=list(window.roots),
        radius=2 * search.D,
        exposure_ms=[hits[0]["t"], hits[-1]["t"]],
        anchors=[anchors[0], anchors[len(anchors) // 2], anchors[-1]],
        gallery_ids={u: values[2] for u, values in search.bank.items()},
        witnesses=hits,
        foreground=peers,
        supported_ticks=len(pts),
    )


def hole_repairs(scene, routes, surface, references, *, read=None):
    """Only the target side is eligible to supply physical centers or templates."""
    estimates, stats = [], Counter()
    src = scene.src
    if not src or src.get("minimap_team_uid") is not None or surface is None:
        return estimates, dict(stats)
    diameter = 100 * src["avatar_diameter_px"] / src["registration"]["rect"][2]
    windows = list(map_hole_windows(scene, surface, diameter, references))
    if not windows:
        return estimates, stats
    stats["suspect_windows"] = len(windows)
    blocked = excluded(scene, surface, {oid for w in windows for oid in w.roots})
    for w in windows:
        if not eligible(scene.raw, routes, src, surface, team=scene.teams[w.uid]):
            continue
        agent = scene.roster[w.uid]["agent"].casefold()
        if sum(p["agent"].casefold() == agent for p in scene.roster.values()) != 1:
            continue
        times = scene.times[w.start : w.stop + 1]
        site = dict(uid=w.uid, start=times[0], end=times[-1])
        search = Search(scene, site, read, excluded=blocked)
        if not search.bank or not _refuted(search, times):
            stats["unverified_site"] += 1
            continue
        exposures = visible_witnesses(search, surface, blocked)
        if not exposures:
            continue
        stats["exposed_windows"] += 1
        proposal = _proposal(search, w, times, surface, blocked, exposures)
        if proposal:
            estimates.append(proposal)
            stats["proposed_windows"] += 1
    return estimates, stats
