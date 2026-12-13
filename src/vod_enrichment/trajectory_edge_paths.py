"""Local alternatives for short off-surface tracks on registered observer maps.

Use local brackets, continuity of a visible team, or independently exposed
portrait pixels around a named carrier. No detector changes ownership.
"""

from collections import Counter
from itertools import pairwise
from math import dist
import cv2
from .alignment import valid_minimap_frame
from .trajectory_covered_visual import eligible, registered_crops
from .trajectory_edge_sites import component, islands, reaches_surface
from .trajectory_edge_cohort import cohort_path, unsupported_island
from .trajectory_edge_carrier import detached_plan
from .trajectory_mark_paths import _sample
from .trajectory_observer_index import _allowed
from .trajectory_slot_visual import _patch
from .trajectory_surface_evidence import _ordinary, _protected
from .trajectory_team_paths import nodes, path_is_unique, solve
from .trajectory_v2 import SPEED


def _refs(scene, uid, start, end, surface):
    """Choose two different images of the player's own portrait on each flank."""
    left, right = [], []
    for t in scene.ot:
        if not (start - 2300 <= t < start or end < t <= end + 1600):
            continue
        p = scene.player(t, uid)
        own = p.get("observation_ids", ())
        if (
            p.get("method") != "v2_track_assignment"
            or len(own) != 1
            or not _allowed(scene, uid, own[0])
            or scene.owners[own[0]] != [uid]
        ):
            continue
        stamp, d = scene.dets[own[0]]
        votes = d.get("visual_identity_scores", {})
        if (
            stamp == t
            and d.get("visual_team_uid") == scene.teams[uid]
            and d.get("detector_score", 0) >= 0.65
            and votes.get(uid, 0) >= 0.75
            and max(votes, key=votes.get) == uid
            and _ordinary(d)
            and reaches_surface(d["center_plot"], surface)
            and reaches_surface(p.get("position"), surface)
            and dist(p["position"], d["center_plot"]) <= 0.5
        ):
            (left if t < start else right).append(own[0])
    return left[-2:], right[:2]


def _continuous(scene, uid, left, right, a, *, rejoin=None):
    segment = scene.player(scene.times[a], uid).get("life_segment_id")
    for i in range(left, right + 1):
        t = scene.times[i]
        raw = scene.raw["frames"][i]
        original = raw["players"][scene.slots[uid]]
        p = scene.player(t, uid)
        tick = scene.obs.get(t)
        if (
            i > left
            and t - scene.times[i - 1] > 120
            or any(
                f.get("cut") or not valid_minimap_frame(f)
                for f in (raw, scene.frames[i], tick)
                if f is not None
            )
            or (uid, t) in scene.barriers
            or original["player_uid"] != uid
            or _protected(p)
            or _protected(original)
            or p.get("life_segment_id") != segment
            or original.get("life_segment_id") != segment
            or i > left
            and i not in (a, rejoin)
            and p.get("break_before")
            or p.get("boundary_reason")
            and i != rejoin
        ):
            return False
    return True


def _layers(scene, island, a, b, surface, refs):
    uid = island.uid
    team = scene.teams[uid]

    def endpoint(i, oid):
        t = scene.times[i]
        return t, [(scene.player(t, uid)["position"], oid, uid, True)]

    result = [endpoint(a - 1, refs[0][-1])]
    for t in scene.ot:
        if not scene.times[a] <= t <= scene.times[b]:
            continue
        options = []
        for entry in nodes(scene.obs[t], scene.tm[t], team, scene.teams, uid):
            xy, oid, owner, _ = entry
            d = scene.dets[oid][1]
            if (
                oid not in island.roots
                and owner != uid
                and _allowed(scene, uid, oid)
                and reaches_surface(xy, surface)
                and _ordinary(d)
                and d.get("visual_team_uid") == team
                and all(scene.teams[v] == team for v in scene.owners[oid])
            ):
                options.append(entry)
        result.append((t, options))
    result.append(endpoint(b + 1, refs[1][0]))
    return result


def _portraits(scene, uid, path, rec):
    """A smooth path through a crowd is insufficient without independent votes."""
    votes = []
    free = clustered = reliable = 0
    n = len(path) - 2
    for _, _, oid, _, close in path[1:-1]:
        d = scene.dets[oid][1]
        free += not scene.owners[oid]
        clustered += close
        if d.get("detector_score", 0) >= 0.60:
            reliable += 1
            scores = d.get("visual_identity_scores", {})
            if scores.get(uid, 0) >= 0.30 and max(scores, key=scores.get) == uid:
                votes.append(oid)
    rec.update(unowned=free, clustered=clustered, hits=n, reliable_centers=reliable)
    if (
        n >= 6
        and reliable >= 0.90 * n
        and (free == n or clustered >= 0.75 * n)
        and len(votes) >= 2
        and scene.dets[votes[-1]][0] - scene.dets[votes[0]][0] >= 150
        and max(scene.dets[k][1]["visual_identity_scores"][uid] for k in votes) >= 0.60
        and any(not scene.owners[k] for k in votes)
    ):
        return votes
    return []


def _appearance(scene, roots, refs, votes, rec, read=None):
    """Compare real native patches against both sides of the proposed path."""
    anchors = refs[0] + refs[1]
    wanted = [*anchors, *roots, *votes]
    scale = 18 / scene.src["avatar_diameter_px"]
    # Cropped icons near a border need the actual adjacent video pixels.
    source = scene.src
    pad = 0
    if not votes:
        pad = int(scene.src["avatar_diameter_px"])
        x, y, w, h = scene.src["registration"]["rect"]
        if min(x, y) < pad:
            return False
        source = dict(
            scene.src,
            registration=dict(
                scene.src["registration"],
                rect=[x - pad, y - pad, w + 2 * pad, h + 2 * pad],
            ),
        )
    crops = registered_crops(
        source,
        scene.src.get("media_path"),
        [scene.dets[i][0] for i in wanted],
        scale,
        read,
    )
    if not crops:
        return False
    patches = {}
    for k in wanted:
        t, d = scene.dets[k]
        center = d.get("center_px")
        if not center or len(center) != 2:
            return False
        patch = _patch(crops[t][1], [(v + pad) * scale - 0.5 for v in center])
        if patch is None:
            return False
        patches[k] = patch

    def match(i, j):
        area = patches[i][2:19, 2:19]
        target = patches[j][4:17, 4:17]
        return cv2.minMaxLoc(cv2.matchTemplate(area, target, cv2.TM_CCOEFF_NORMED))[1]

    flank = max(match(i, j) for i in refs[0] for j in refs[1])
    old = max(match(i, j) for i in roots for j in anchors)
    if not votes:
        rec.update(tail_fit=flank, old_fit=old)
        return flank >= 0.60 and old < 0.30 and flank - old >= 0.35
    fits = [max(match(i, j) for j in anchors) for i in votes]
    rec.update(flank_fit=flank, old_fit=old, portrait_hits=sum(f >= 0.4 for f in fits))
    return (
        flank >= 0.40
        and old < 0.30
        and flank - old >= 0.20
        and rec["portrait_hits"] >= 2
    )


def _proposal(scene, island, a, b, surface, diameter, rec, read):
    uid = island.uid
    start, end = scene.times[a], scene.times[b]
    refs = _refs(scene, uid, start, end, surface)
    if any(len(side) != 2 for side in refs):
        rec["status"] = "insufficient_flanks"
        return None
    left = scene.index[scene.dets[refs[0][0]][0]]
    right = scene.index[scene.dets[refs[1][-1]][0]]
    if not _continuous(scene, uid, left, right, a):
        rec["status"] = "life_or_view_boundary"
        return None
    for i, group in zip((a - 1, b + 1), refs):
        xy = scene.player(scene.times[i], uid).get("position")
        if not reaches_surface(xy, surface) or any(
            dist(xy, scene.dets[oid][1]["center_plot"]) > diameter for oid in group
        ):
            rec["status"] = "unfixed_boundary"
            return None
    layers = _layers(scene, island, a, b, surface, refs)
    path = solve(layers)
    ticks = [t for t, _ in layers[1:-1]]
    votes = _portraits(scene, uid, path, rec)
    if (
        not votes
        or len(path) - 2 < 0.9 * len(ticks)
        or any(
            not 0 < tb - ta <= 350 or dist(xa, xb) > SPEED * (tb - ta)
            for (ta, xa, *_), (tb, xb, *_) in pairwise(path)
        )
    ):
        rec["status"] = "weak_alternative"
        return None
    if not path_is_unique(
        layers, path, diameter, uid, scene.obs, scene.teams, ticks, rec
    ):
        return None
    if not _appearance(scene, island.roots, refs, votes, rec, read):
        rec["status"] = "unverified_portraits"
        return None
    stamps = [x[0] for x in path]
    points = [(t, *_sample(path, stamps, t)) for t in scene.times[a : b + 1]]
    if any(not reaches_surface(xy, surface) for _, xy, _ in points):
        rec["status"] = "outside_surface"
        return None
    return dict(
        uid=uid,
        kind="off_surface_local_bracket",
        start=start,
        end=end,
        radius=max(8.0, diameter),
        rejected_roots=list(island.roots),
        anchors=refs[0] + refs[1],
        vote_ids=votes,
        points=points,
        **rec,
    )


def _cohort(scene, island, a, b, surface, diameter, rec, read):
    uid = island.uid
    end = scene.times[b + 1]
    anchor = scene.player(end, uid)
    before = scene.player(scene.times[a - 1], uid)
    rec["status"] = "unfixed_boundary"
    if (
        before.get("position") is not None
        or before.get("method") != "expired_observer_prior"
        or island.after != end
        or not anchor.get("break_before")
        or anchor.get("boundary_reason") != "unsupported_prior_reacquisition"
        or anchor.get("method") != "v2_track_assignment"
        or len(anchor.get("observation_ids", ())) != 1
        or not reaches_surface(anchor.get("position"), surface)
    ):
        return None
    _, right = _refs(scene, uid, scene.times[a], scene.times[b], surface)
    if len(right) != 2 or any(
        dist(scene.dets[k][1]["center_plot"], anchor["position"]) > diameter
        for k in right
    ):
        return None
    last = scene.index[scene.dets[right[-1]][0]]
    if not _continuous(scene, uid, a, last, a, rejoin=b + 1):
        rec["status"] = "life_or_view_boundary"
        return None
    # Neither reference may have skipped an independent track switch.
    for i in range(b + 1, last + 1):
        p = scene.player(scene.times[i], uid)
        if (
            not reaches_surface(p.get("position"), surface)
            or dist(p["position"], anchor["position"]) > diameter
            or p.get("method") not in ("v2_track_assignment", "v2_bracket")
        ):
            return None
    points = cohort_path(scene, uid, a, b, surface, diameter, rec)
    if not points:
        rec["status"] = "unconfirmed_group"
        return None
    if not _appearance(scene, island.roots, [right[:1], right[1:]], [], rec, read):
        rec["status"] = "unverified_portraits"
        return None
    del rec["status"]
    return dict(
        uid=uid,
        kind="off_surface_team_estimate",
        start=scene.times[a],
        end=scene.times[b],
        radius=max(8.0, 2 * diameter),
        rejected_roots=list(island.roots),
        anchors=right,
        points=points,
        **rec,
    )


def _bracketed(scene, island, diameter):
    left, right = island.before, island.after
    if left is None or right is None:
        return False
    first, dl = scene.dets[island.roots[0]]
    last, dr = scene.dets[island.roots[-1]]
    return (
        first - left < 3200
        and right - last <= 5000
        and dist(dl["center_plot"], scene.player(left, island.uid)["position"])
        > 2 * diameter
        and dist(dr["center_plot"], scene.player(right, island.uid)["position"])
        > 2 * diameter
    )


def edge_repairs(scene, routes, surface, references, *, read=None):
    if (
        not eligible(scene.raw, routes, scene.src, surface)
        or scene.src.get("minimap_team_uid") is not None
    ):
        return [], {}
    diameter = (
        100 * scene.src["avatar_diameter_px"] / scene.src["registration"]["rect"][2]
    )
    plans = []
    stats = Counter()
    for island in islands(scene, surface, diameter):
        one_sided = unsupported_island(scene, island, diameter, surface)
        bracketed = _bracketed(scene, island, diameter)
        single = len(island.roots) == 1
        if not (one_sided or bracketed or single):
            continue
        bounds = component(scene, island, references)
        if not bounds:
            stats["fragmented_dependencies"] += 1
            continue
        a, b = bounds
        if a == 0 or b + 1 >= len(scene.times):
            stats["unbounded"] += 1
            continue
        if single and all(
            scene.player(scene.times[i], island.uid).get("position") is None
            for i in (a - 1, b + 1)
        ):
            plan = detached_plan(
                scene, island, a, b, surface, diameter, stats, read, references
            )
            if plan:
                plans.append(plan)
            continue
        if not (one_sided or bracketed):
            continue
        if scene.times[b] - scene.times[a] > (10000 if one_sided else 4000):
            stats["unbounded"] += 1
            continue
        rec = {}
        propose = _cohort if one_sided else _proposal
        plan = propose(scene, island, a, b, surface, diameter, rec, read)
        if plan:
            plans.append(plan)
        stats[rec.get("status", "proposed")] += 1
    return plans, dict(stats)
