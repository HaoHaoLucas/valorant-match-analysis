"""Find compact, off-surface detections without altering global assignment."""

from dataclasses import dataclass
from math import dist, isfinite
from .trajectory_observer_index import _allowed
from .trajectory_surface_evidence import _ordinary, _protected
from .trajectory_team_paths import valid_point


@dataclass(frozen=True)
class Island:
    uid: str
    roots: tuple
    before: float | None
    after: float | None


def _suspect(scene, uid, t, surface):
    p = scene.player(t, uid)
    ids = p.get("observation_ids", ())
    if (
        len(ids) != 1
        or p.get("method") != "v2_track_assignment"
        or _protected(p)
        or not _allowed(scene, uid, ids[0])
        or scene.owners[ids[0]] != [uid]
    ):
        return False
    stamp, d = scene.dets[ids[0]]
    if (
        stamp != t
        or not _ordinary(d)
        or d.get("visual_team_uid") not in (None, scene.teams[uid])
    ):
        return False
    # The assignment and the box must both be off the registered surface.
    return dist(p["position"], d["center_plot"]) < 0.5 and all(
        0.95 <= surface.distance_at(xy) < float("inf")
        for xy in (p["position"], d["center_plot"])
    )


def _corroborated(scene, uid, roots, diameter):
    """A nearby independent portrait or named carrier vetoes the suspicion."""
    first, d0 = scene.dets[roots[0]]
    last = scene.dets[roots[-1]][0]
    if any(
        first - 150 <= t <= last + 150 and d.get("player_uid") == uid
        for t, d in scene.spk.items()
    ):
        return True
    return any(
        d["detection_id"] not in roots
        and valid_point(d.get("center_plot"))
        and dist(d0["center_plot"], d["center_plot"]) < diameter
        and d.get("visual_team_uid") == scene.teams[uid]
        and d.get("detector_score", 0) > 0.60
        and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.60
        for t in scene.ot
        if first - 600 <= t <= last + 600
        for d in scene.obs[t]["detections"]
    )


def islands(scene, surface, diameter):
    """Segment consecutive detections. A map edge alone never justifies a repair."""
    for uid in scene.slots:
        measured = [
            t
            for t in scene.times
            if (p := scene.player(t, uid)).get("observation_ids")
            and valid_point(p.get("position"))
        ]

        def xy(t):
            return scene.player(t, uid)["position"]

        i = 0
        while i < len(measured):
            start = i
            first = last = measured[i]
            i += 1
            if not _suspect(scene, uid, first, surface):
                continue
            while i < len(measured):
                t = measured[i]
                if (
                    t - last > 225
                    or dist(xy(t), xy(last)) > diameter
                    or not _suspect(scene, uid, t, surface)
                ):
                    break
                last = t
                i += 1
            times = measured[start:i]
            if (
                last - first > 1000
                or any(dist(xy(t), xy(first)) >= diameter / 2 for t in times)
                or not scene.continuous(
                    scene.times[scene.index[first] : scene.index[last] + 1], uid
                )
            ):
                continue
            roots = tuple(scene.player(t, uid)["observation_ids"][0] for t in times)
            if _corroborated(scene, uid, roots, diameter):
                continue
            yield Island(
                uid,
                roots,
                measured[start - 1] if start else None,
                measured[i] if i < len(measured) else None,
            )


def component(scene, island, references):
    """Return the entire dependency interval or none. Never edit isolated pieces."""
    uid = island.uid
    roots = set(island.roots)
    affected = []
    for i, t in enumerate(scene.times):
        p = scene.player(t, uid)
        if not any(roots.intersection(p.get(k, ())) for k in references):
            continue
        if (
            p.get("method")
            not in (
                "v2_track_assignment",
                "v2_bracket",
                "v2_registered_edge_approach",
                "v2_last_or_next_location",
            )
            or not valid_point(p.get("position"))
            or p.get("position_candidates")
            or p.get("native_neighbor_ids")
            or set(p.get("observation_ids", ())) - roots
        ):
            return None
        affected.append(i)
    if not affected or affected[-1] - affected[0] + 1 != len(affected):
        return None
    return affected[0], affected[-1]


def reaches_surface(xy, surface):
    if not valid_point(xy):
        return False
    value = surface.distance_at(xy)
    return isfinite(value) and 0 <= value <= 0.75
