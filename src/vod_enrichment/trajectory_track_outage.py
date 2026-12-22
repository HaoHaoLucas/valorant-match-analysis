"""Recover a mirrored portrait on a short, self-contained minimap interval."""

from itertools import groupby, pairwise
from math import dist

from .alignment import valid_minimap_frame
from .trajectory_branch_paths import _arbitrate
from .trajectory_observer_index import _allowed, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import _coverage, registered_scene
from .trajectory_track_mirror import _clear


def _disputed(s, u, v, times):
    """A stationary uncolored icon splits its identity between mirrored agents."""
    roots = []
    site = s.player(times[0], u).get("position")
    if not site or not s.player(times[0], u).get("break_before"):
        return
    for t in times:
        p = s.player(t, u)
        if not p.get("position") or dist(site, p["position"]) > 1:
            return
        ids = p.get("observation_ids", ())
        if not ids:
            if p.get("method") not in ("v2_last_or_next_location", "v2_bracket"):
                return
            continue
        if len(ids) != 1 or p.get("method") != "v2_track_assignment":
            return
        oid = ids[0]
        if not _allowed(s, u, oid) or s.owners[oid] != [u]:
            return
        stamp, d = s.dets[oid]
        if (
            stamp != t
            or not _ordinary(d)
            or d.get("visual_team_uid") is not None
            or _score(d, v) < 0.2
            or _score(d, u) + _score(d, v) < 0.9
            or dist(d["center_plot"], site) > 1
        ):
            return
        roots.append(oid)
    if len(roots) < 8:
        return
    rejected = set(roots)
    if any(set(s.player(t, u).get("support_ids", ())) - rejected for t in times) or any(
        rejected.intersection(s.player(t, u).get("identity_support_ids", ()))
        for t in s.times
        if t < times[0] or t > times[-1]
    ):
        return
    return roots


def _handoff(s, u, v, times, roots):
    """The other player repeatedly acquires the same icon while it is held."""
    # A post-revival or post-teleport sighting cannot identify the earlier
    # icon. Only unsupported tracker resets may interrupt the rival's route.
    if (
        not s.native_span(v, times)
        or not s.continuous(times, v, allow_tracker_break=True)
        or any(
            s.player(t, v).get("boundary_reason")
            not in (None, "unsupported_prior_reacquisition")
            for t in times
        )
    ):
        return
    last, d = s.dets[roots[-1]]
    observations = []
    for t in times:
        if t <= last:
            continue
        p = s.player(t, v)
        ids = p.get("observation_ids", ())
        if not ids:
            continue
        if len(ids) != 1 or not _allowed(s, v, ids[0]):
            return
        oid = ids[0]
        stamp, box = s.dets[oid]
        if (
            stamp != t
            or not _ordinary(box)
            or s.owners[oid] != [v]
            or box.get("visual_team_uid") not in (None, s.teams[v])
            or box.get("detector_score", 0) < 0.75
            or dist(d["center_plot"], box["center_plot"]) > 1
            or (_score(box, v) < 0.2 and _score(box, u) > 0)
        ):
            return
        if _score(box, v) >= 0.2:
            observations.append(oid)
    tail = times[s.index[last] - s.index[times[0]] + 1 :]
    if (
        len(observations) >= 5
        and max(_score(s.dets[o][1], v) for o in observations) >= 0.5
        and s.dets[observations[0]][0] - last <= 150
        and _clear(s, v, tail)
    ):
        return observations


def _emergence(s, surface, u, ticks, roots):
    """Require a distinct, previously unclaimed portrait in the same interval."""
    witnesses = []
    for t in ticks:
        for d in s.obs[t]["detections"]:
            if d.get("named_pov_evidence", {}).get("player_uid") == u:
                return
            if (
                not _ordinary(d)
                or d.get("visual_team_uid") != s.teams[u]
                or _score(d, u) < 0.15
                or d.get("detector_score", 0) < 0.8
            ):
                continue
            oid = d["detection_id"]
            if (
                t <= s.dets[roots[-1]][0]
                or not _allowed(s, u, oid)
                or not s.replacement_center(u, oid)
                or surface.distance_at(d["center_plot"]) > 1.5
                or max(d["visual_identity_scores"].values()) > _score(d, u)
            ):
                return
            witnesses.append((t, oid))
    if (
        len(witnesses) < 3
        or max(_score(s.dets[o][1], u) for _, o in witnesses) < 0.6
        or any(not 0 < b - a <= 250 for (a, _), (b, _) in pairwise(witnesses))
    ):
        return
    return witnesses


def _proposal(s, surface, u, v, times, ticks):
    roots = _disputed(s, u, v, times)
    if not roots or not _clear(s, u, times):
        return
    handoff = _handoff(s, u, v, times, roots)
    if not handoff:
        return
    witnesses = _emergence(s, surface, u, ticks, roots)
    if not witnesses:
        return
    tracks = []
    for peer, team in s.teams.items():
        if u == peer or team != s.teams[u] or not _clear(s, peer, times):
            continue
        path = _coverage(s, surface, u, set(roots), times, ticks, peer)
        if path and all(
            dist(path[s.index[t] - s.index[times[0]]][0], s.dets[o][1]["center_plot"])
            <= 3
            for t, o in witnesses
        ):
            tracks.append(path)
    if len(tracks) != 1:
        return
    (path,) = tracks
    if any(
        dist(xy, path[0][0]) > 5 or dist(xy, s.dets[roots[0]][1]["center_plot"]) < 12
        for xy, _ in path
    ):
        return
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="mirror_handoff_before_outage",
        start=times[0],
        end=times[-1],
        anchors=[o for _, o in witnesses],
        calibration_ids=handoff,
        points=[(t, xy, ids) for t, (xy, ids) in zip(times, path, strict=True)],
        rejected_roots=roots,
        radius=7,
    )


def _plans(s, surface):
    """Use each visible interval independently. No observations cross a cut."""
    for visible, group in groupby(s.times, lambda t: valid_minimap_frame(s.tm[t])):
        if not visible:
            continue
        times = list(group)
        if (
            times[0] == s.times[0]
            or times[-1] == s.times[-1]
            or not 1200 <= times[-1] - times[0] <= 3000
        ):
            continue
        ticks = [t for t in times if t in s.obs]
        for u in sorted(s.teams):
            agent = s.roster[u].get("agent")
            rivals = [
                v
                for v in s.teams
                if s.teams[v] != s.teams[u] and s.roster[v].get("agent") == agent
            ]
            if agent and len(rivals) == 1:
                plan = _proposal(s, surface, u, rivals[0], times, ticks)
                if plan:
                    yield plan


def repair(raw, routes, source, *, surface):
    scene = registered_scene(raw, routes, source, surface=surface)
    if scene is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(scene, list(_plans(scene, surface)), surface=surface)
