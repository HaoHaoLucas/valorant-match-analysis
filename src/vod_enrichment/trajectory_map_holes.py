"""Find repeated assignments to small enclosed holes in the registered map.

A hole is a reason to look for independent evidence in the video. It is
never a reason on its own to remove a position or to choose a teammate.
"""

from dataclasses import dataclass
from itertools import groupby
from math import dist

import cv2

from .trajectory_observer_index import _allowed, _root
from .trajectory_static_marks import _crossings, _visible
from .trajectory_surface_evidence import _ordinary
from .trajectory_team_paths import valid_point


@dataclass(frozen=True)
class HoleWindow:
    uid: str
    start: int
    stop: int
    center: tuple
    roots: tuple
    contradictions: int


def _centers(surface, diameter):
    """Closed components in the artwork, in units of the current avatar size."""
    if not hasattr(surface, "distance") or not hasattr(surface, "scale"):
        return
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (surface.distance > 0.55).astype("uint8"), connectivity=8
    )
    rows, cols = labels.shape
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if (
            x == 0
            or y == 0
            or x + w == cols
            or y + h == rows
            or min(w, h) < 0.60 * max(w, h)
            or area < 0.55 * w * h
            or not 0.25 * diameter <= min(w, h) / surface.scale
            or max(w, h) / surface.scale > 1.5 * diameter
        ):
            continue
        center = tuple((centroids[i] / surface.scale).tolist())
        if surface.distance_at(center) >= 0.95:
            yield center


def _contradictions(scene, uid, ticks, center, diameter):
    """Require the same artifact while the player is dead or seen far away."""
    away = []
    for t in ticks:
        state = scene.player(t, uid)
        if state.get("life_state") == "dead" or (
            state.get("life_state") == "alive"
            and _root(scene, t, uid)
            and dist(center, state["position"]) > 2 * diameter
        ):
            away.append(t)
    return len(away) if away and max(away) - min(away) >= 400 else 0


def _intervals(scene, uid, center, diameter, references):
    roots = set()
    for t in scene.times:
        p = scene.player(t, uid)
        if (
            p.get("observation_ids")
            and valid_point(p.get("position"))
            and dist(center, p["position"]) < 0.35 * diameter
        ):
            roots.update(p["observation_ids"])
    if not roots:
        return
    affected = [
        i
        for i, t in enumerate(scene.times)
        if any(roots.intersection(scene.player(t, uid).get(f, ())) for f in references)
    ]
    # Split at untouched frames, even if the same symbol reappears immediately.
    for _, indices in groupby(enumerate(affected), key=lambda row: row[1] - row[0]):
        group = [i for _, i in indices]
        a, b = group[0], group[-1]
        times = scene.times[a : b + 1]
        if not 1000 <= times[-1] - times[0] <= 20000:
            continue
        if not scene.continuous(times, uid, opening=a == 0):
            continue
        if (
            a
            and not scene.player(times[0], uid).get("break_before")
            and scene.player(scene.times[a - 1], uid).get("position")
        ):
            continue
        if b + 1 < len(scene.times):
            following = scene.player(scene.times[b + 1], uid)
            if following.get("position") and not following.get("break_before"):
                continue
        yield a, b, times


def _roots(scene, uid, times, center, surface, diameter):
    """Include lookback portraits. Never use a generated portrait as a witness."""
    native, all_ids = [], []
    for t in times:
        p = scene.player(t, uid)
        pos = p.get("position")
        if (
            not valid_point(pos)
            or dist(center, pos) > 0.35 * diameter
            or surface.distance_at(pos) < 0.90
            or p.get("method")
            not in (
                "v2_track_assignment",
                "native_portrait_evidence",
                "v2_bracket",
                "v2_last_or_next_location",
            )
        ):
            return ()
        ids = p.get("observation_ids", ())
        if not ids:
            continue
        if len(ids) != 1 or scene.owners[ids[0]] != [uid]:
            return ()
        oid = ids[0]
        all_ids.append(oid)
        if oid not in scene.dets:
            if (
                p.get("method") != "native_portrait_evidence"
                or t not in scene.obs
                or oid != f"portrait:{t:.6f}:{uid}"
            ):
                return ()
            continue
        stamp, d = scene.dets[oid]
        if (
            stamp != t
            or not _ordinary(d)
            or not _allowed(scene, uid, oid)
            or dist(pos, d["center_plot"]) > 0.5
            or dist(center, d["center_plot"]) > 0.30 * diameter
        ):
            return ()
        native.append(oid)
    if not native or _crossings(
        list(scene.obs.values()), center, uid, scene.teams[uid]
    ).intersection(native):
        return ()
    return tuple(all_ids)


def map_hole_windows(scene, surface, diameter, references):
    """Measure recurrence across the whole round, then vet each continuous interval."""
    for center in _centers(surface, diameter):
        # Require an assigned native box. Most map holes are never visited.
        near = {
            oid: t
            for oid, (t, d) in scene.dets.items()
            if valid_point(d.get("center_plot"))
            and dist(center, d["center_plot"]) < 0.30 * diameter
            and _visible(scene.obs[t])
            and _visible(scene.tm[t])
        }
        ticks = set(near.values())
        if len(ticks) < 30 or max(ticks) - min(ticks) < 12000:
            continue
        suspects = {u for oid in near for u in scene.owners.get(oid, ())}
        for uid in sorted(suspects):
            count = _contradictions(scene, uid, ticks, center, diameter)
            if count < 4:
                continue
            for start, stop, times in _intervals(
                scene, uid, center, diameter, references
            ):
                roots = _roots(scene, uid, times, center, surface, diameter)
                if roots:
                    yield HoleWindow(uid, start, stop, center, roots, count)
