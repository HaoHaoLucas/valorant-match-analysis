"""Recover a competing Yoru track from simultaneous native portraits."""

from bisect import bisect_left
from itertools import pairwise
from math import dist

from .trajectory_dual_paths import _candidates
from .trajectory_decoys import _drops
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _root, _allowed
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary


def _alternates(s, uid):
    """Keep a unique, unclaimed alternative, never another player's measurement."""
    run = []
    for t in s.ot:
        state = s.player(t, uid)
        if not state.get("position") or not s.continuous([t], uid, conditional=True):
            continue
        ds = [
            d
            for d in _candidates(s, t, uid)
            if _ordinary(d)
            and not s.owners[d["detection_id"]]
            and dist(state["position"], d["center_plot"]) >= 3
        ]
        if not ds or any(dist(d["center_plot"], ds[0]["center_plot"]) > 2 for d in ds):
            continue
        d = max(ds, key=lambda d: d["detector_score"])
        xy = d["center_plot"]
        if run:
            dt = t - run[-1][0]
            if (
                dt > 2200
                or dist(xy, run[-1][1]) > 1.5 + 0.008 * dt
                or not s.continuous(
                    s.times[s.index[run[-1][0]] : s.index[t] + 1], uid, conditional=True
                )
            ):
                yield run
                run = []
        run.append((t, xy, [d["detection_id"]], int(_root(s, t, uid))))
    if run:
        yield run


def _straight_stall(primary, run):
    """Require a straight departing portrait, a long stop and a turning rival."""
    start, origin = primary[0]
    stop, tip = primary[-1]
    length = dist(origin, tip)
    if len(primary) < 60 or length < 7.5 or dist(tip, run[-1][1]) < 10:
        return False

    def deviation(p, a, b):
        return abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / max(
            0.1, dist(a, b)
        )

    if any(deviation(p, origin, tip) > 1.5 for _, p in primary):
        return False
    if any(dist(p, tip) > 1.5 for t, p in primary if t >= stop - 3000):
        return False
    if sum(t >= stop - 3000 for t, p in primary) < 18:
        return False
    if stop - start <= 3000 or not 1.8 < length / ((stop - start - 3000) / 1000) < 5.5:
        return False
    return sum(deviation(q, run[0][1], run[-1][1]) > 3 for _, q, _, _ in run) >= 5


def _follow(s, uid, run):
    """Require a stalled primary and independent evidence favoring its rival."""
    times = s.times
    start, end = run[0][0], run[-1][0]
    if not 1200 <= end - start <= 12500 or sum(r[3] for r in run) < 12:
        return
    primary = [(t, s.player(t, uid)["position"]) for t, _, _, strong in run if strong]
    stop, xy = primary[-1]
    stationary = [t for t, q in primary if stop - 1700 <= t and dist(q, xy) < 1.4]
    if len(stationary) < 6 or stop - stationary[0] < 650 or dist(run[-1][1], xy) < 7:
        return
    # Stop gathering witnesses at the first view, life or displacement boundary.
    a = s.index[start]
    last = stop
    survivors = []
    for t in s.ot:
        if t <= stop:
            continue
        if t > stop + 3400 or not s.continuous(
            times[s.index[stop] : s.index[t] + 1],
            uid,
            conditional=True,
            allow_tracker_break=True,
        ):
            break
        if _root(s, t, uid) and dist(s.player(t, uid)["position"], xy) < 2:
            last = t
            survivors = []
            continue
        if t - last > 1600:
            break
        ds = _candidates(s, t, uid)
        if any(dist(d["center_plot"], xy) < 3 for d in ds):
            survivors = []
            break
        matches = [
            d
            for d in ds
            if dist(d["center_plot"], run[-1][1]) <= 4
            and _ordinary(d)
            and (
                not s.owners[d["detection_id"]] or s.owners[d["detection_id"]] == [uid]
            )
        ]
        if len(matches) == 1:
            survivors.append((t, matches[0]["detection_id"]))
    anchors = []
    travel = dist(primary[0][1], xy)
    drops = [
        after
        for before, after in _drops(s.raw, uid)
        if start - 3700 <= after <= start
        and s.continuous(
            times[bisect_left(times, before) : a + 1],
            uid,
            conditional=True,
            allow_tracker_break=True,
        )
    ]
    if len(survivors) >= 4 and survivors[-1][0] - survivors[0][0] >= 180:
        reason = "surviving_portrait"
        anchors = [oid for _, oid in survivors]
    elif (
        len(drops) == 1
        and len(primary) >= 40
        and stop - stationary[0] >= 1000
        and travel >= 8
        and dist(run[-1][1], xy) >= 12
    ):
        reason = "charge_and_stall"
    elif _straight_stall(primary, run):
        reason = "straight_stall_and_turn"
    elif (
        travel < 2
        and len(primary) >= 25
        and dist(run[0][1], run[-1][1]) >= 6
        and s.player(start, uid).get("break_before")
    ):
        # The moving alternative continues the measured track immediately
        # before a tracker reset. A camera cut cannot serve as that reset.
        prior = [
            t
            for t in s.ot
            if start - 1200 <= t < start
            and _root(s, t, uid)
            and dist(s.player(t, uid)["position"], run[0][1]) < 6
        ]
        if len(prior) < 4 or not s.continuous(
            times[s.index[prior[-4]] : a], uid, conditional=True
        ):
            return
        if (
            s.player(start, uid).get("boundary_reason")
            or start - times[a - 1] > 120
            or s.player(start, uid).get("life_segment_id")
            != s.player(times[a - 1], uid).get("life_segment_id")
        ):
            return
        anchors = [s.player(t, uid)["observation_ids"][0] for t in prior[-4:]]
        reason = "moving_continuation"
        # The last few detections before a cut may show only the stationary
        # primary. Include those roots only within this continuous segment.
        for t in s.ot:
            if t <= last:
                continue
            if t - stop > 350 or not s.continuous(
                times[s.index[stop] : s.index[t] + 1], uid, conditional=True
            ):
                break
            p = s.player(t, uid)
            if not p.get("position") or dist(p["position"], xy) > 1.5:
                break
            if p.get("observation_ids"):
                last = t
    else:
        return
    b = s.index[last]
    if b <= a or last - end > 1500:
        return
    oldstates = [s.player(t, uid) for t in times[a : b + 1]]
    if any(not p.get("position") for p in oldstates):
        return
    roots = {oid for p in oldstates for oid in p.get("observation_ids", ())}
    if not roots or any(
        s.owners[oid] != [uid] or not _allowed(s, uid, oid) for oid in roots
    ):
        return
    while a > 0 and roots.intersection(
        s.player(times[a - 1], uid).get("support_ids", ())
    ):
        a -= 1
    while b + 1 < len(times) and roots.intersection(
        s.player(times[b + 1], uid).get("support_ids", ())
    ):
        b += 1
    if (
        not s.continuous(times[a : b + 1], uid, conditional=True)
        or times[b] - end > 2400
    ):
        return
    for t in times[a : b + 1]:
        if any(
            d.get("named_pov_evidence", {}).get("player_uid") == uid
            for d in s.obs.get(t, {}).get("detections", ())
        ):
            return
    path = _knots([row for row in run if row[0] <= last])
    pts = [r[0] for r in path]
    if len(path) < 10 or max(y - x for x, y in pairwise(pts)) > 2200:
        return
    if any(
        dist(old, _sample(path, pts, min(max(pts[0], t), pts[-1]))[0]) > 3
        for t, old, _, _ in run
        if t <= last
    ):
        return
    points = [
        (t, *_sample(path, pts, min(max(pts[0], t), pts[-1]))) for t in times[a : b + 1]
    ]
    # Blend only short, physically compatible joins.
    for i, side in ((a - 1, 0), (b + 1, -1)):
        if not 0 <= i < len(times):
            continue
        adj = s.player(times[i], uid)
        if not adj.get("position") or s.player(times[max(i, a)], uid).get(
            "break_before"
        ):
            continue
        join = dist(adj["position"], points[side][1])
        if join > 8:
            return
        for t, pos, _ in points:
            weight = max(0, 1 - abs(t - times[i]) / max(550, join * 100))
            for axis in range(2):
                pos[axis] += weight * (adj["position"][axis] - pos[axis])
    return dict(
        uid=uid,
        kind="surviving_portrait_estimate",
        points=points,
        start=times[a],
        end=times[b],
        anchors=anchors,
        reason=reason,
        rejected_roots=sorted(roots),
        radius=6,
        observed_pairs=len(primary),
        last_primary=last,
        stop=xy,
        first_survivor=survivors[0][0] if reason == "surviving_portrait" else None,
    )


def proposals(s):
    for u, r in s.roster.items():
        if r["agent"] == "yoru":
            for run in _alternates(s, u):
                plan = _follow(s, u, run)
                if plan:
                    yield plan
