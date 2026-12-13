"""Retire isolated, out-of-bounds identity anchors before observer tracking."""

from itertools import groupby, pairwise
from math import dist

from .alignment import valid_minimap_frame
from .trajectory_observer_index import ObserverIndex, _allowed, _is_native
from .trajectory_team_paths import anchored_measurements, observer_timeline, valid_point
from .trajectory_v2 import SPEED


def _protected(p):
    return (
        p.get("life_state") != "alive"
        or p.get("provenance", {}).get("human_confirmed")
        or any(
            p.get(k)
            for k in (
                "verified_life_return",
                "identity_conflict",
                "position_region",
                "camera_gap_estimate",
                "verified_displacement",
                "rejected_observation_ids",
            )
        )
    )


def _ordinary(d):
    return _is_native(d) and not any(
        k in d
        for k in (
            "named_pov_evidence",
            "shared_uids",
            "native_portrait_evidence",
            "native_arc_evidence",
            "casualty_evidence",
            "pov_uids",
        )
    )


def _independent_return(scene, timeline, uid, after, rejected, surface):
    """Follow a weak return to a directly identified portrait, never back to the suspect."""
    prior = None
    verified = None
    for t in scene.ot:
        if t < after[0]:
            continue
        if t - after[0] > 2000:
            break
        p = scene.player(t, uid)
        ids = anchored_measurements(timeline, scene.index[t], p)
        if (
            len(ids) != 1
            or not _allowed(scene, uid, ids[0])
            or surface.distance_at(p["position"]) > 0.75
            or any(
                rejected.intersection(p.get(k, ()))
                for k in ("identity_support_ids", "support_ids", "native_neighbor_ids")
            )
        ):
            return
        if prior:
            dt = t - prior[0]
            if (
                p.get("break_before")
                or not 0 < dt <= 200
                or dist(prior[1], p["position"]) > SPEED * dt + 0.5
            ):
                return
        prior = t, p["position"]
        d = scene.dets[ids[0]][1]
        votes = d.get("visual_identity_scores", {})
        if (
            p.get("identity_status") == "assigned"
            and d.get("detector_score", 0) >= 0.65
            and votes.get(uid, 0) >= 0.8
            and votes[uid] > max((v for u, v in votes.items() if u != uid), default=0)
        ):
            verified = ids[0]
        if verified and t >= after[-1]:
            return t, verified


def _check(scene, timeline, uid, run, after, surface):
    """A single weak box is insufficient. Require an assigned root, a
    physically remote excursion, then two consecutive on-map measurements."""
    first, last = run[0], run[-1]
    if (
        len(after) != 2
        or last - first > 1500
        or any(b - a > 200 for a, b in pairwise(run))
        or after[0] - last > 3000
        or after[1] - after[0] > 150
    ):
        return
    points = [scene.player(t, uid) for t in run]
    if not any(
        p["position_source"] == "observed" and p["identity_status"] == "assigned"
        for p in points
    ):
        return
    end = scene.player(after[0], uid)["position"]
    for t in after:
        p = scene.player(t, uid)
        if (
            p.get("method") != "v2_track_assignment"
            or p["position_source"] not in ("observed", "tracked")
            or surface.distance_at(p["position"]) > 0.75
            or dist(end, p["position"]) > 2
            or not anchored_measurements(timeline, scene.index[t], p)
        ):
            return
    rejected = {oid for p in points for oid in p.get("observation_ids", ())}
    confirmed = _independent_return(scene, timeline, uid, after, rejected, surface)
    if not confirmed:
        return
    checked_until, confirmation_id = confirmed
    segment = points[0].get("life_segment_id")
    view = scene.obs.get(first, {}).get("segment_id")
    if view is None:
        return
    for i in range(scene.index[first], scene.index[checked_until] + 1):
        t = scene.times[i]
        p = scene.player(t, uid)
        f = scene.raw["frames"][i]
        if (
            not valid_minimap_frame(scene.frames[i])
            or not valid_minimap_frame(f)
            or f.get("cut")
            or scene.frames[i].get("cut")
            or _protected(p)
            or p.get("life_segment_id") != segment
            or (uid, t) in scene.barriers
            or t > after[0]
            and p.get("break_before")
            or i > scene.index[first]
            and t - scene.times[i - 1] > 120
            or (
                t in scene.obs
                and (
                    scene.obs[t].get("cut")
                    or scene.obs[t].get("segment_id") != view
                    or not valid_minimap_frame(scene.obs[t])
                )
            )
        ):
            return
        original = next(
            person for person in f["players"] if person["player_uid"] == uid
        )
        if _protected(original) or original.get("life_segment_id") != segment:
            return
    ids = []
    for t, p in zip(run, points, strict=True):
        if (
            p.get("method") != "v2_track_assignment"
            or p["position_source"] not in ("observed", "tracked")
            or len(p.get("observation_ids", ())) != 1
            or dist(p["position"], end) < 12
        ):
            return
        oid = p["observation_ids"][0]
        if (
            not _allowed(scene, uid, oid)
            or scene.owners[oid] != [uid]
            or scene.dets[oid][0] != t
        ):
            return
        d = scene.dets[oid][1]
        if (
            not _ordinary(d)
            or dist(d["center_plot"], p["position"]) > 0.5
            or surface.distance_at(d["center_plot"]) <= 4
        ):
            return
        ids.append(oid)
    for t, s in scene.spk.items():
        if first - 150 <= t <= after[0] + 150 and s.get("player_uid") == uid:
            return
    return dict(
        player_uid=uid,
        start_ms=first,
        end_ms=last,
        anchor_ids=ids,
        nearest_surface=min(surface.distance_at(p["position"]) for p in points),
        reacquired_ms=after,
        return_confirmation_id=confirmation_id,
        clearance=min(dist(end, p["position"]) for p in points),
    )


def exclude_surface_anchors(raw, baseline, source, *, surface):
    """Withhold only the disputed identity, preserving boxes and all original life states.

    Keep a competing off-map box from silently succeeding the rejected anchor.
    Gaps and breaks are left to the normal solver. No path crosses a cut here.
    """
    digest = raw.get("provenance", {}).get("media_sha256")
    if (
        surface is None
        or not digest
        or source.get("media_sha256") != digest
        or raw.get("roster") != source.get("roster")
        or raw.get("map_uid") != source.get("map_id")
        or any(v.get("minimap_team_uid") is not None for v in (raw, source, baseline))
    ):
        return []
    timeline = observer_timeline(raw, baseline)
    scene = ObserverIndex(raw, baseline, source, timeline=timeline)
    windows = []
    for uid in scene.slots:
        positions = [
            t
            for t in scene.times
            if scene.player(t, uid).get("observation_ids")
            and valid_point(scene.player(t, uid).get("position"))
        ]

        def outside(i):
            return surface.distance_at(scene.player(positions[i], uid)["position"]) > 4

        for far, numbers in groupby(range(len(positions)), key=outside):
            if not far:
                continue
            indexes = list(numbers)
            run = [positions[i] for i in indexes]
            after = positions[indexes[-1] + 1 : indexes[-1] + 3]
            window = _check(scene, timeline, uid, run, after, surface)
            if window:
                windows.append(window)
    for w in windows:
        uid = w["player_uid"]
        excluded = []
        roots = [scene.dets[oid] for oid in w["anchor_ids"]]
        for t in scene.ot:
            if (
                not w["start_ms"] <= t <= w["end_ms"] + 200
                or t >= w["reacquired_ms"][0]
            ):
                continue
            for d in scene.obs[t]["detections"]:
                oid = d["detection_id"]
                if (
                    _ordinary(d)
                    and surface.distance_at(d["center_plot"]) > 4
                    and not set(scene.owners[oid]) - {uid}
                    and _allowed(scene, uid, oid)
                    and any(
                        abs(t - stamp) <= 200
                        and dist(d["center_plot"], root["center_plot"]) <= 3
                        for stamp, root in roots
                    )
                ):
                    d["suppressed_uids"] = sorted(
                        set(d.get("suppressed_uids", ())) | {uid}
                    )
                    excluded.append(oid)
        w["suppressed_ids"] = excluded
    return windows
