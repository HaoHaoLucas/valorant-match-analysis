"""Recover a short out-and-back detour onto a mirrored opponent's track."""

from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_observer_index import _allowed, _root, _score
from .trajectory_surface_evidence import _ordinary
from .trajectory_sustained import registered_scene
from .trajectory_team_paths import carrier_conflict
from .trajectory_track_mirror import _bracket, _clear


def _return(s, u, b):
    """A tracked center needs a second, independently recognized portrait."""
    first = s.player(b, u)
    ids = first.get("observation_ids", ())
    if (
        len(ids) != 1
        or not _allowed(s, u, ids[0])
        or s.owners[ids[0]] != [u]
        or first.get("position_source") not in ("tracked", "observed")
        or first.get("method") != "v2_track_assignment"
    ):
        return
    stamp, box = s.dets[ids[0]]
    if (
        stamp != b
        or not _ordinary(box)
        or box.get("visual_team_uid") not in (None, s.teams[u])
        or dist(first["position"], box["center_plot"]) > 0.5
    ):
        return
    for t in s.ot:
        if not b < t <= b + 500:
            continue
        p = s.player(t, u)
        if p.get("position_source") != "observed":
            continue
        ids = p.get("observation_ids", ())
        if len(ids) != 1:
            return
        oid = ids[0]
        if not oid or not _allowed(s, u, oid) or s.owners[oid] != [u]:
            return
        ts, d = s.dets[oid]
        if (
            ts == t
            and _ordinary(d)
            and d.get("visual_team_uid") in (None, s.teams[u])
            and d.get("detector_score", 0) >= 0.8
            and _score(d, u) >= 0.8
            and p.get("position")
            and dist(p["position"], d["center_plot"]) <= 0.5
            and dist(first["position"], d["center_plot"]) <= 2
            and _clear(s, u, s.times[s.index[b] : s.index[t] + 1])
        ):
            return oid


def _proposal(s, surface, u, v, a, block, b):
    left = s.player(a, u)["position"]
    right = s.player(b, u)["position"]
    span = s.times[s.index[a] : s.index[b] + 1]
    if (
        not 1200 <= b - a <= 3500
        or dist(left, right) > 4
        or not _root(s, a, u)
        or not _clear(s, u, span)
        or not _clear(s, v, s.times[s.index[a] : s.index[block[-1]] + 1])
    ):
        return
    witness = _return(s, u, b)
    if not witness:
        return
    ids, shared = [], []
    for t in block:
        p, q = s.player(t, u), s.player(t, v)
        if (
            len(p["observation_ids"]) != 1
            or not q.get("position")
            or dist(p["position"], q["position"]) > 2.5
            or min(dist(p["position"], xy) for xy in (left, right)) < 10
        ):
            return
        oid = p["observation_ids"][0]
        if oid not in s.dets or s.dets[oid][0] != t:
            return
        detection = s.dets[oid][1]
        if (
            not _ordinary(detection)
            or dist(p["position"], detection["center_plot"]) > 0.5
        ):
            return
        ids.append(oid)
        if v in s.owners[oid]:
            shared.append(oid)
    if len(shared) < 3 or ids[-len(shared) :] != shared:
        return
    # Do not let a local repair prune the disputed player's identity support
    # in a different part of the round.
    if any(
        oid in ids
        for t in s.times
        if t <= a or t >= b
        for oid in s.player(t, u).get("identity_support_ids", ())
    ):
        return
    times = span[1:-1]
    # A named badge can contradict a detour directly. Without that evidence
    # require both legs to approach the tracker speed cap, with rival ownership
    # and team colour independently corroborating the collision.
    badge = carrier_conflict(
        s.raw, u, [dict(video_ms=t, replacement=s.player(t, u)) for t in times]
    )
    if not badge and (
        len(shared) < 5
        or not any(s.dets[o][1].get("visual_team_uid") == s.teams[v] for o in shared)
        or dist(left, s.player(block[0], u)["position"]) < 0.015 * (block[0] - a)
        or dist(right, s.player(block[-1], u)["position"]) < 0.015 * (b - block[-1])
    ):
        return
    ticks = [t for t in times if t in s.obs]
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == u
        or (
            d["detection_id"] not in ids
            and _ordinary(d)
            and d.get("visual_team_uid") == s.teams[u]
            and _score(d, u) >= 0.85
            and d.get("detector_score", 0) >= 0.75
            and dist(d["center_plot"], left) > 6
            and (
                not s.player(t, v).get("position")
                or dist(d["center_plot"], s.player(t, v)["position"]) > 2
            )
        )
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    peers = [
        w for w in s.teams if w != u and s.teams[w] == s.teams[u] and _clear(s, w, span)
    ]
    points = _bracket(s, surface, u, peers, times, ticks, ids[0], left, right)
    if not points:
        return
    # Some observations also supplied a separate player's identity score.
    # Preserve that reference without assigning a position to that player.
    references = {
        oid
        for f in s.frames
        for p in f["players"]
        if p["player_uid"] != u
        for oid in p.get("identity_support_ids", ())
    }
    identity = [oid for oid in ids if oid not in shared and oid in references]
    return dict(
        uid=u,
        kind="reacquired_team_estimate",
        reason="mirrored_overlap",
        start=times[0],
        end=times[-1],
        anchors=s.player(a, u)["observation_ids"] + s.player(b, u)["observation_ids"],
        points=points,
        calibration_ids=[witness],
        other_owner=v,
        attribution_only_ids=shared + identity,
        identity_only_ids=identity,
        rejected_roots=ids,
        radius=7,
        badge_conflict=badge,
    )


def _plans(s, surface):
    for u in sorted(s.teams):
        agent = s.roster[u].get("agent")
        rivals = [
            v
            for v in s.teams
            if s.teams[v] != s.teams[u] and s.roster[v].get("agent") == agent
        ]
        if not agent or len(rivals) != 1:
            continue
        stamps = [
            t
            for t in s.ot
            if s.player(t, u).get("observation_ids") and s.player(t, u).get("position")
        ]
        jumps = [
            i
            for i, (a, b) in enumerate(pairwise(stamps))
            if dist(s.player(a, u)["position"], s.player(b, u)["position"]) >= 10
        ]
        for i, j in pairwise(jumps):
            if 3 <= j - i <= 30:
                plan = _proposal(
                    s,
                    surface,
                    u,
                    rivals[0],
                    stamps[i],
                    stamps[i + 1 : j + 1],
                    stamps[j + 1],
                )
                if plan:
                    yield plan


def repair(raw, routes, source, *, surface):
    s = registered_scene(raw, routes, source, surface=surface)
    if s is None:
        return dict(windows=[], applied_cells=0)
    return _arbitrate(s, list(_plans(s, surface)), surface=surface)
