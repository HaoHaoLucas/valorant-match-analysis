"""Distinguish simultaneous portraits using motion, a persistent duplicate and later separation."""

from bisect import bisect_left, bisect_right
from collections import Counter
from math import dist
from .trajectory_observer_index import _root, _score, _allowed, _continuous, _is_native


def _candidates(scene, t, uid):
    return [
        det
        for det in scene.obs[t]["detections"]
        if det.get("visual_team_uid") == scene.teams[uid]
        and _allowed(scene, uid, det["detection_id"])
        and det.get("detector_score", 0) >= 0.55
        and _score(det, uid) >= 0.80
        and _is_native(det)
    ]


def _side(scene, t, uid, other, radius, last=None):
    alternatives = []
    for det in _candidates(scene, t, uid):
        pos = det["center_plot"]
        if dist(pos, other) < radius * 1.5:
            continue
        ids = scene.owners[det["detection_id"]]
        if any(
            scene.teams.get(v) != scene.teams[uid]
            or scene.player(t, v).get("position_source") != "group_shared"
            or _score(det, v) > 0.15
            for v in ids
        ):
            continue
        if last is None or dist(pos, last) <= 0.4 * radius:
            alternatives.append(det)
    if not alternatives:
        return None
    if any(
        dist(det["center_plot"], p["center_plot"]) > 0.65 * radius
        for p in alternatives
        for det in alternatives
    ):
        return None
    if last is None:
        return max(alternatives, key=lambda det: det["detector_score"])
    return min(
        alternatives,
        key=lambda det: (dist(det["center_plot"], last), -det["detector_score"]),
    )


def _duplicate_tracks(scene, uid, radius):
    run = []
    for t in scene.ot:
        p = scene.player(t, uid)
        old = p["position"]
        det = None
        if old and p.get("identity_status") == "ambiguous" and _root(scene, t, uid):
            det = _side(
                scene, t, uid, old, radius, run[-1][2]["center_plot"] if run else None
            )
        if run and (
            det is None or t - run[-1][0] > 150 or dist(run[-1][1], old) > radius * 0.4
        ):
            yield run
            run = []
            if det is not None:
                det = _side(scene, t, uid, old, radius)
        if det is not None:
            run.append((t, old, det))
    if run:
        yield run


def dual_repairs(scene):
    radius = (
        scene.raw["avatar_diameter_px"] * 100 / scene.src["registration"]["rect"][2]
    )
    plans = []
    stats = Counter()
    for uid, player in scene.roster.items():
        if player["agent"].casefold() != "yoru":
            continue

        def pos(t):
            return scene.player(t, uid).get("position")

        for run in _duplicate_tracks(scene, uid, radius):
            stats["duplicates"] += 1
            start = run[0][0]
            end = run[-1][0]
            if end - start < 1800 or len(run) < 15:
                stats["short"] += 1
                continue
            # Clone-like primary branch: long rectilinear constant velocity into a sustained stall.
            stop = run[-1][1]
            b = max(
                (t for t, x, det in run if dist(x, stop) >= 0.25 * radius), default=None
            )
            if b is None or end - b < 1000:
                stats["no_stall"] += 1
                continue
            pre = scene.ot[bisect_left(scene.ot, b - 1650) : bisect_right(scene.ot, b)]
            if (
                not pre
                or b - pre[0] < 1500
                or not all(_root(scene, t, uid) for t in pre)
                or dist(pos(pre[0]), pos(b)) < 1.2 * radius
            ):
                stats["no_run"] += 1
                continue
            s = pre[0]
            error = max(
                dist(
                    pos(t),
                    [x + (y - x) * (t - s) / (b - s) for x, y in zip(pos(s), pos(b))],
                )
                for t in pre
            )
            if error > 0.12 * radius:
                stats["nonlinear"] += 1
                continue
            trail = [(t, det) for t, x, det in run]
            # Follow only fresh, consistent points across an existing interpolation.
            after = scene.ot[
                bisect_right(scene.ot, end) : bisect_right(scene.ot, end + 2000)
            ]
            for t in after:
                p = scene.player(t, uid)
                if (
                    p["position_source"] != "interpolated"
                    or p["identity_status"] != "ambiguous"
                ):
                    break
                if t - trail[-1][0] > 150:
                    break
                det = _side(scene, t, uid, stop, radius, trail[-1][1]["center_plot"])
                if not det:
                    break
                trail.append((t, det))
            last = trail[-1][0]
            ep = trail[-1][1]["center_plot"]
            post = [t for t in after if t > last and _root(scene, t, uid)]
            if not post or post[0] - last > 200:
                stats["no_return"] += 1
                continue
            rejoin = post[0]
            pinned = [
                t
                for t in after
                if t > last
                and any(
                    dist(det["center_plot"], stop) < radius * 0.25
                    for det in _candidates(scene, t, uid)
                )
            ]
            if dist(pos(rejoin), ep) < 0.6 * radius and last - end >= 600:
                reason = "alternative_rejoined"
            elif (
                dist(pos(rejoin), ep) > 2 * radius
                and dist(pos(rejoin), stop) > radius
                and len(pinned) >= 4
                and pinned[-1] - last >= 500
                and last - end >= 180
            ):
                reason = "stationary_duplicate_after_switch"
            else:
                stats["unclear_switch"] += 1
                continue
            finish = max(rejoin, pinned[-1] if pinned else rejoin)
            first = min(start, s)
            if (
                not _continuous(
                    scene,
                    scene.times[scene.index[first] : scene.index[finish] + 1],
                    uid,
                )
                or len(
                    {
                        scene.obs[t].get("segment_id")
                        for t in scene.ot
                        if first <= t <= finish
                    }
                )
                != 1
            ):
                stats["boundary"] += 1
                continue
            if any(
                v.get("player_uid") == uid
                and start <= t <= last
                and dist(v["center"], pos(scene.nearby(t))) <= v["radius_percent"]
                for t, v in scene.spk.items()
            ):
                stats["carrier"] += 1
                continue
            pts = []
            for i, (t, det) in enumerate(trail):
                pts.append([t, det["center_plot"], [det["detection_id"]]])
                if i + 1 >= len(trail):
                    break
                t2, q2 = trail[i + 1]
                for x in scene.times[scene.index[t] + 1 : scene.index[t2]]:
                    pt = [
                        v + (w - v) * (x - t) / (t2 - t)
                        for v, w in zip(det["center_plot"], q2["center_plot"])
                    ]
                    pts.append([x, pt, [det["detection_id"], q2["detection_id"]]])
            if any(
                not pos(t) or scene.player(t, uid).get("identity_status") != "ambiguous"
                for t, _, _ in pts
            ):
                stats["protected_frame"] += 1
                continue
            plans.append(
                dict(
                    uid=uid,
                    kind=reason,
                    start=start,
                    end=last,
                    radius=radius,
                    original_support=[
                        scene.player(t, uid)["observation_ids"][0] for t, _, _ in run
                    ],
                    rejoin=rejoin,
                    pinned=pinned,
                    stall=b,
                    run_start=s,
                    fit_error=error,
                    points=pts,
                )
            )
            stats["accepted"] += 1
    return plans, dict(stats)
