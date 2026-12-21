"""Reconcile Yoru portraits when a decoy outlives a switch or a track converges."""

from bisect import bisect_left, bisect_right
from itertools import pairwise
from math import dist

from .trajectory_branch_paths import _arbitrate
from .trajectory_decoys import _drops
from .trajectory_dual_paths import _candidates
from .trajectory_hole_paths import _knots
from .trajectory_observer_index import _root
from .trajectory_opening_paths import _sample
from .trajectory_surface_evidence import _ordinary
from .trajectory_surviving_portrait import _alternates
from .trajectory_sustained import registered_scene


def _continuous(s, times, u):
    return s.continuous(times, u) and not any(
        s.raw["frames"][s.index[t]].get("cut") for t in times
    )


def _switch(s, u, run, drop):
    """The old portrait persists after a remote return, the rival vanishes."""
    first, end = run[0][0], run[-1][0]
    after = [t for t in s.ot if end < t <= end + 600]
    if len(after) < 5:
        return
    arrival = after[0]
    landing = s.player(arrival, u)
    if (
        not landing.get("break_before")
        or not _root(s, arrival, u)
        or arrival - end > 120
    ):
        return
    if not _continuous(s, s.times[s.index[arrival] : s.index[after[-1]] + 1], u):
        return
    last = s.player(end, u)
    if (
        landing.get("life_segment_id") != last.get("life_segment_id")
        or last.get("method") != "v2_last_or_next_location"
    ):
        return
    old = last["position"]
    rival = run[-1][1]
    dest = landing["position"]
    if dist(old, rival) < 10 or min(dist(old, dest), dist(rival, dest)) < 18:
        return
    # Require the clone near the old prior on both sides of the switch.
    # A newly appearing third portrait cannot by itself prove continuity.
    before = [t for t, _, _, _ in run if end - t <= 650]
    paired = sum(
        any(dist(d["center_plot"], old) < 5 for d in _candidates(s, t, u))
        for t in before
    )
    if paired < 5:
        return
    anchors = []
    for t in after:
        if not _root(s, t, u) or dist(s.player(t, u)["position"], dest) > 5:
            return
        ds = _candidates(s, t, u)
        if any(dist(d["center_plot"], rival) < 5 for d in ds):
            return
        remaining = [
            d
            for d in ds
            if s.available_center(u, d["detection_id"])
            and _ordinary(d)
            and dist(d["center_plot"], old) < 5
        ]
        if len(remaining) == 1:
            anchors.extend(
                [remaining[0]["detection_id"], *s.player(t, u)["observation_ids"]]
            )
    if len(anchors) < 10:
        return
    # A short stretch of merged portraits may separate the fork from the
    # first usable rival. Require a measured start and cover throughout.
    a = s.index[first]
    if first - drop > 1600:
        if first - drop > 4800 or max(dist(xy, rival) for _, xy, _, _ in run) > 1:
            return
        prior = [
            t
            for t in s.ot
            if drop <= t < drop + 1200
            and _root(s, t, u)
            and dist(s.player(t, u)["position"], rival) < 1.5
        ]
        if not prior:
            return
        start = prior[-1]
        stamps = [t for t in s.ot if start < t < first]
        cover = [
            t
            for t in stamps
            if any(
                d.get("visual_team_uid") == s.teams[u]
                and _ordinary(d)
                and d.get("detector_score", 0) >= 0.6
                and dist(d["center_plot"], rival) < 2.5
                for d in s.obs[t]["detections"]
            )
        ]
        if (
            len(cover) < 0.65 * len(stamps)
            or max(b - a for a, b in pairwise([start, *cover, first])) > 600
        ):
            return
        a = s.index[start] + 1
        run = [
            (
                start,
                s.player(start, u)["position"],
                s.player(start, u)["observation_ids"],
                1,
            ),
            *run,
        ]
    return a, s.index[arrival] - 1, run, anchors, "departing_portrait"


def _rejoin(s, u, run, drop):
    """A stalled double and a moving rival lead to a directly measured return."""
    if run[0][0] - drop > 1500:
        return
    # Stop before a possible exchange of the two tracks at convergence.
    close = next(
        (i for i, r in enumerate(run[1:], 1) if r[0] - run[i - 1][0] > 450), len(run)
    )
    run = run[:close]
    if len(run) < 35:
        return
    primary = [(t, s.player(t, u)["position"]) for t, xy, ids, root in run if root]
    if len(primary) < 25:
        return
    stop, tip = primary[-1]
    stall = [(t, xy) for t, xy in primary if t >= stop - 1200]
    if (
        len(stall) < 10
        or stall[-1][0] - stall[0][0] < 900
        or max(dist(p, tip) for _, p in stall) > 1
    ):
        return
    if max(dist(xy, s.player(t, u)["position"]) for t, xy, _, _ in run) < 11:
        return
    if dist(run[0][1], run[-1][1]) < 8:
        return
    first, last = run[0][0], run[-1][0]
    # Do not retire a teammate's shared observation. Begin after the overlap.
    a = s.index[first]
    for t, _, _, _ in run:
        if any(
            s.owners[oid] != [u] for oid in s.player(t, u).get("observation_ids", ())
        ):
            a = s.index[t] + 1
    if a >= len(s.times) or s.times[a] - first > 1200:
        return
    b = s.index[last]
    while (
        b + 1 < len(s.times)
        and s.times[b + 1] - last <= 400
        and s.player(s.times[b + 1], u).get("method") == "v2_bracket"
    ):
        b += 1
    following = [t for t in s.ot if s.times[b] < t <= last + 650]
    if len(following) < 5 or not _continuous(
        s, s.times[b : s.index[following[-1]] + 1], u
    ):
        return
    matches = [
        t
        for t in following
        if _root(s, t, u) and dist(s.player(t, u)["position"], run[-1][1]) < 4
    ]
    if len(matches) < 5:
        return
    if dist(run[-1][1], tip) > 6:
        if any(
            dist(d["center_plot"], tip) < 3
            for t in following
            for d in _candidates(s, t, u)
        ):
            return
    elif (
        stop - first < 5000
        or dist(primary[0][1], tip) < 8
        or sum(1 for t, pos in primary if dist(pos, tip) < 1) < 35
    ):
        return
    return (
        a,
        b,
        run,
        [s.player(t, u)["observation_ids"][0] for t in matches],
        "rejoining_portrait",
    )


def _proposal(s, u, run, drops):
    first, last = run[0][0], run[-1][0]
    if len(run) < 24 or not 1600 <= last - first <= 10500:
        return
    if any(not s.available_center(u, oid) for _, _, ids, _ in run for oid in ids):
        return
    triggers = [
        (before, after)
        for before, after in drops
        if first - 4800 <= after <= first + 200
    ]
    if len(triggers) != 1:
        return
    before, drop = triggers[0]
    result = _switch(s, u, run, drop) or _rejoin(s, u, run, drop)
    if not result:
        return
    a, b, run, anchors, reason = result
    roots = {
        oid
        for t in s.times[a : b + 1]
        for oid in s.player(t, u).get("observation_ids", ())
    }
    if not roots or any(s.owners[oid] != [u] for oid in roots):
        return
    while a and roots.intersection(s.player(s.times[a - 1], u).get("support_ids", ())):
        a -= 1
    while b + 1 < len(s.times) and roots.intersection(
        s.player(s.times[b + 1], u).get("support_ids", ())
    ):
        b += 1
    times = s.times[a : b + 1]
    if not _continuous(s, s.times[min(a, bisect_left(s.times, before)) : b + 1], u):
        return
    ticks = s.ot[bisect_left(s.ot, times[0]) : bisect_right(s.ot, times[-1])]
    if any(s.dets[oid][1].get("named_pov_evidence") for oid in anchors):
        return
    if any(
        d.get("named_pov_evidence", {}).get("player_uid") == u
        for t in ticks
        for d in s.obs[t]["detections"]
    ):
        return
    if sum(_root(s, t, u) for t in ticks) < 20:
        return
    path = _knots(run)
    pts = [r[0] for r in path]
    if len(path) < 0.85 * len(run) or times[-1] - pts[-1] > 400:
        return
    # The only long interval permitted is the independently checked
    # overlap beginning at the last retained portrait before the fork.
    measured = pts[1:] if pts[0] < times[0] and reason == "departing_portrait" else pts
    if max(y - x for x, y in pairwise(measured)) > 500:
        return
    points = [(t, *_sample(path, pts, min(max(t, pts[0]), pts[-1]))) for t in times]
    for edge, index in ((0, a - 1), (-1, b + 1)):
        if index < 0 or index >= len(s.times):
            return
        p = s.player(s.times[index], u)
        if edge == -1 and reason == "departing_portrait" and p.get("break_before"):
            continue
        if not p.get("position"):
            return
        delta = dist(points[edge][1], p["position"])
        if delta > 10:
            return
        for t, xy, ids in points:
            w = max(0, 1 - abs(t - s.times[index]) / max(550, delta * 110))
            if w:
                ids.extend(p.get("observation_ids", ()))
                for i in range(2):
                    xy[i] += w * (p["position"][i] - xy[i])
    return dict(
        uid=u,
        kind="surviving_portrait_estimate",
        reason=reason,
        points=points,
        start=times[0],
        end=times[-1],
        rejected_roots=sorted(roots),
        anchors=anchors,
        observed_pairs=len(run),
        charge_ms=drop,
        radius=6,
    )


def repair(raw, routes, source, *, surface):
    if not any(p.get("agent") == "yoru" for p in routes["roster"]):
        return dict(windows=[], applied_cells=0)
    s = registered_scene(raw, routes, source, surface=surface)
    if not s:
        return dict(windows=[], applied_cells=0)
    plans = []
    for u, r in s.roster.items():
        if r["agent"] != "yoru":
            continue
        drops = _drops(raw, u)
        if drops:
            for run in _alternates(s, u):
                plan = _proposal(s, u, run, drops)
                if plan:
                    plans.append(plan)
    return _arbitrate(s, plans, surface=surface)
