"""Optional opening-paths provider. Native unassigned portraits only.

No model, map asset or video is opened here. The caller supplies an existing
registered Surface and a function returning exact minimap crops keyed by PTS.
The proposal has the current opening-paths schema and never rewrites detections.
"""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist

import numpy as np

from .trajectory_covered_visual import eligible, registered_crops
from .trajectory_moving_priors import measured, run_anchors
from .trajectory_observer_index import ObserverIndex, _allowed
from .trajectory_opening_paths import _sample
from .trajectory_prior_paths import _continuous, _reachable
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import carrier_conflict, observer_timeline
from .trajectory_v2 import SPEED


def _plan(scene, timeline, uid, times, stop, anchor, surface):
    frames, stamps, index, teams, obs, ticks, barriers = timeline
    states = [frame["players"][scene.slots[uid]] for frame in frames]
    b = index[stop]
    a = next((i for i in range(b) if states[i]["life_state"] == "alive"), None)
    if a is None or not 3000 <= stop - stamps[a] <= 5500 or stop - stamps[0] > 12000:
        return
    if stamps[a:b] != [t for t in times if t >= stamps[a]]:
        return
    support = [anchor["detection_id"]]
    if any(
        p.get("life_state") != "unknown"
        or p.get("observation_ids")
        or p.get("position")
        and p.get("support_ids") != support
        for p in states[:a]
    ):
        return
    if (
        states[b].get("observation_ids") != support
        or not measured(scene, uid, stop)
        or surface.distance_at(states[b]["position"]) > 0.75
        or any(
            p["identity_status"] != "ambiguous"
            or p.get("position_region")
            or p.get("identity_support_ids")
            or p.get("observation_ids")
            or p.get("native_neighbor_ids")
            or p.get("position_candidates")
            or p.get("provenance", {}).get("human_confirmed")
            or (i > a and p.get("break_before"))
            or dist(p["position"], states[b]["position"]) > 0.5
            for i, p in enumerate(states[a:b], a)
        )
    ):
        return
    strong = [
        t
        for t in ticks
        if stop <= t <= stop + 500 and measured(scene, uid, t, strong=True)
    ]
    if (
        len(strong) < 3
        or not _reachable(states, stamps, b, index[strong[2]])
        or not _continuous(
            scene.raw, frames, states, stamps, a, index[strong[2]], barriers, obs, ticks
        )
    ):
        return
    peers = [v for v in teams if teams[v] == teams[uid]]
    if len(peers) != 5 or len({scene.roster[v].get("agent") for v in peers}) != 5:
        return
    diam = float(scene.raw.get("avatar_diameter_px", 0))
    if not 12 <= diam <= 32 or not obs[stop].get("roi_px"):
        return
    inside = ticks[bisect_left(ticks, stamps[a]) : bisect_left(ticks, stop)]
    if (
        not inside
        or inside[0] - stamps[a] > 100
        or any(t - s > 200 for s, t in pairwise([*inside, stop]))
    ):
        return
    pool = {}
    for t in inside:
        tick = obs[t]
        if tick.get("roi_px") != obs[stop]["roi_px"]:
            return
        points = []
        for q in tick["detections"]:
            oid = q["detection_id"]
            if (
                q.get("visual_team_uid") != teams[uid]
                or q.get("detector_score", 0) < 0.65
            ):
                continue
            if (
                not _allowed(scene, uid, oid)
                or scene.owners[oid]
                or q.get("shared_uids")
                or q.get("native_arc_evidence")
                or q.get("casualty_evidence")
                or q.get("reappearance")
                or not q.get("center_px")
                or surface.distance_at(q["center_plot"]) > 0.75
                or max(q.get("visual_identity_scores", {}).values(), default=0) >= 0.8
            ):
                continue
            if any(
                d.get("center_px")
                and scene.owners[d["detection_id"]]
                and dist(d["center_px"], q["center_px"]) < diam
                for d in tick["detections"]
            ):
                points.append(q)
        if points:
            pool[t] = points
    if len(pool) < 5 or min(pool) - stamps[a] > 150:
        return
    bank = {}
    for v in peers:
        candidates = []
        for t in ticks[
            bisect_left(ticks, stamps[a]) : bisect_right(ticks, stop + 5500)
        ]:
            q = measured(scene, v, t, strong=True)
            if (
                not q
                or q["detector_score"] < 0.8
                or not q.get("center_px")
                or obs[t].get("roi_px") != obs[stop]["roi_px"]
                or scene.owners[q["detection_id"]] != [v]
                or scene.player(t, v)["position_source"] != "observed"
                or scene.player(t, v).get("life_segment_id")
                != scene.player(stop, v).get("life_segment_id")
            ):
                continue
            gap = min(
                (
                    dist(q["center_px"], d["center_px"])
                    for d in obs[t]["detections"]
                    if d is not q
                    and d.get("center_px")
                    and d.get("detector_score", 0) >= 0.6
                ),
                default=2 * diam,
            )
            if gap >= 0.8 * diam:
                candidates.append((min(2 * diam, gap), q["detector_score"], t, q))
        seeds = sorted(candidates, reverse=True)[:10]
        if len(seeds) < 5 or max(k[2] for k in seeds) - min(k[2] for k in seeds) < 200:
            return
        bank[v] = [(t, q) for _, _, t, q in seeds]
    return a, b, states, inside, pool, bank, diam


def _templates(bank, images, radius):
    result = {}
    for v, rows in bank.items():
        patches = []
        for t, q in rows:
            x, y = map(round, q["center_px"])
            im = images[t]
            if (
                min(x, y) < radius
                or y + radius >= im.shape[0]
                or x + radius >= im.shape[1]
            ):
                return {}
            patches.append(im[y - radius : y + radius + 1, x - radius : x + radius + 1])
        result[v] = np.median(patches, axis=0)
    return result


def _match(templates, image, center, blocked, radius):
    # Compare every identity on identical visible support for each shift.
    x, y = map(round, center)
    if (
        min(x, y) <= radius
        or x + radius + 1 >= image.shape[1]
        or y + radius + 1 >= image.shape[0]
    ):
        return []
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disk = xx**2 + yy**2 <= round(0.875 * radius) ** 2
    winners = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            visible = disk.copy()
            for ox, oy in blocked:
                visible &= (xx + x + dx - ox) ** 2 + (
                    yy + y + dy - oy
                ) ** 2 >= radius**2
            n = int(visible.sum())
            if n < disk.sum() / 3:
                continue
            values = image[
                y + dy - radius : y + dy + radius + 1,
                x + dx - radius : x + dx + radius + 1,
            ][visible]
            for v, template in templates.items():
                delta = np.abs(values - template[visible]).mean(axis=1)
                error = float(np.minimum(delta, 90).mean())
                rec = (error, v, n)
                winners[v] = min(winners.get(v, rec), rec)
    return sorted(winners.values())


def _prefix(scene, uid, pool, bank, diam, images):
    radius = round(diam / 2)
    templates = _templates(bank, images, radius)
    if not templates:
        return []
    hits = []
    for t, rows in pool.items():
        blocked = [
            d["center_px"]
            for d in scene.obs[t]["detections"]
            if d.get("center_px")
            and scene.owners[d["detection_id"]]
            and d.get("detector_score", 0) >= 0.55
        ]
        votes = []
        for q in rows:
            rank = _match(templates, images[t], q["center_px"], blocked, radius)
            if (
                len(rank) == len(bank)
                and rank[0][1] == uid
                and rank[0][0] <= 35
                and rank[1][0] - rank[0][0] >= 10
            ):
                votes.append((t, q, rank[0][0], rank[1][0] - rank[0][0], rank[0][2]))
        if len(votes) > 1:
            return []
        if votes:
            if hits and t - hits[-1][0] > 160:
                break
            hits.append(votes[0])
    if (
        len(hits) < 5
        or hits[-1][0] - hits[0][0] < 300
        or sum(cost <= 25 and lead >= 15 for _, _, cost, lead, _ in hits) < 3
    ):
        return []
    return hits


def _proposal(scene, timeline, uid, plan, surface, images):
    a, b, states, inside, pool, bank, diam = plan
    _, times, index, teams, obs, _, _ = timeline
    hits = _prefix(scene, uid, pool, bank, diam, images)
    if not hits or hits[0][0] - times[a] > 150:
        return
    end = states[b]["position"]
    path = [(t, q["center_plot"], [q["detection_id"]]) for t, q, *_ in hits]
    path.append((times[b], end, states[b]["observation_ids"]))
    pts = [p[0] for p in path]
    if (
        dist(path[0][1], end) < 10
        or times[b] - pts[-2] > 4500
        or any(
            dist(p[1], q[1]) > SPEED * (q[0] - p[0]) + 1e-6 for p, q in pairwise(path)
        )
    ):
        return
    width = obs[times[b]]["roi_px"][2]
    if not width:
        return
    diameter = diam * 100 / width
    support = []
    for t in inside:
        point, _ = _sample(path, pts, max(pts[0], t))
        for q in obs[t]["detections"]:
            if (
                _allowed(scene, uid, q["detection_id"])
                and q.get("visual_team_uid") == teams[uid]
                and q.get("detector_score", 0) >= 0.7
                and q.get("visual_identity_scores", {}).get(uid, 0) >= 0.8
                and dist(point, q["center_plot"]) > diameter
            ):
                return
        peers = [
            v
            for v in teams
            if v != uid
            and teams[v] == teams[uid]
            and measured(scene, v, t)
            and dist(scene.player(t, v)["position"], point) <= diameter
        ]
        if peers:
            support.append(t)
    if len(support) < 0.85 * len(inside) or any(
        y - x > 350 for x, y in pairwise([times[a], *support, times[b]])
    ):
        return
    changes = []
    for i in range(a, b):
        xy, ids = _sample(path, pts, max(pts[0], times[i]))
        if surface.distance_at(xy) > 0.75:
            return
        old = states[i]
        new = dict(old)
        retire_measurements(old, new)
        new.update(
            position=xy,
            method="opening_crowd_estimate",
            position_source="extrapolated",
            identity_candidates=[uid],
            support_ids=ids,
            break_before=(i == a),
            uncertainty={
                "radius_percent": max(
                    6.0, old.get("uncertainty", {}).get("radius_percent", 0)
                )
            },
        )
        changes.append(
            dict(player_uid=uid, video_ms=times[i], window_id=0, replacement=new)
        )
    if carrier_conflict(scene.raw, uid, changes):
        return
    audit = dict(
        status="proposed",
        player_uid=uid,
        start_ms=times[a],
        end_ms=times[b - 1],
        anchor_ms=times[b],
        anchor_id=states[b]["observation_ids"][0],
        evidence="unclaimed_partial_portraits",
        ticks=len(inside),
        nearby_ticks=len(support),
        samples=[
            dict(
                video_ms=t,
                detection_id=q["detection_id"],
                error=err,
                margin=lead,
                visible_px=n,
            )
            for t, q, err, lead, n in hits
        ],
        templates={
            u: [q["detection_id"] for _, q in pairs] for u, pairs in bank.items()
        },
    )
    return audit, changes


def propose_partial_opening(
    raw, routes, *, surface, source=None, get_images=None, _timeline=None
):
    empty = {"windows": [], "proposals": []}
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return empty
    if get_images is None and not eligible(raw, routes, source, surface):
        return empty
    tl = _timeline or observer_timeline(raw, routes)
    scene = ObserverIndex(raw, routes, timeline=tl)
    plans = []
    for uid in scene.slots:
        for ts, stop, q in run_anchors(scene, uid):
            plan = _plan(scene, tl, uid, ts, stop, q, surface)
            if plan:
                plans.append((uid, plan))
    if len(plans) != 1:
        return empty
    uid, plan = plans[0]
    wanted = set(plan[4]) | {t for group in plan[5].values() for t, q in group}
    if get_images is None:
        rect = source["registration"]["rect"]
        if any(list(scene.obs[t]["roi_px"]) != list(rect) for t in wanted):
            return empty
        crops = registered_crops(source, source.get("media_path"), wanted, 1)
        images = {k: value[1] for k, value in crops.items()}
    else:
        images = get_images(sorted(wanted))
    if images is None or set(images) != wanted:
        return empty
    if any(
        im is None
        or im.shape != (scene.obs[t]["roi_px"][3], scene.obs[t]["roi_px"][2], 3)
        or im.dtype != np.uint8
        for t, im in images.items()
    ):
        return empty
    answer = _proposal(scene, tl, uid, plan, surface, images)
    if not answer:
        return empty
    return {"windows": [answer[0]], "proposals": answer[1]}
