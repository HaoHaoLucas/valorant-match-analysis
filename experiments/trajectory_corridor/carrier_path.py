"""Use independent side-card and minimap Spike readings to review weak tracks.

Every estimate belongs to a native frame. The marker does not claim a
portrait, change life state, or supply an identity without the side card.
"""

from bisect import bisect_left, bisect_right
from itertools import combinations, groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .carrier_marker import sample_times
from .mirrored_brackets import _continuous
from .physical_paths import _repair
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _tracks(readings):
    """A change of holder splits the track even if the marker was obscured."""
    claims = [(i, k) for i, (_, k, _) in enumerate(readings) if k]
    # A blank card between two different holders cannot establish when the
    # handoff happened. Neither side may borrow a marker inside that interval.
    handoffs = {
        i
        for (a, left), (b, right) in pairwise(claims)
        if left != right
        for i in range(a + 1, b)
    }
    for uid in sorted({k for _, k in claims}):
        path = []
        named = False
        previous = None
        for i, (t, holder, xy) in enumerate(readings):
            if path:
                last, prev, _ = path[-1]
                # Require uninterrupted side-card confirmation for longer marker gaps.
                named = named and holder == uid and t - previous <= 250
                if (
                    holder not in (None, uid)
                    or t - last > (1450 if named else 665)
                    or (xy is not None and dist(prev, xy) > 0.009 * (t - last) + 1)
                ):
                    if len(path) >= 4:
                        yield uid, path
                    path = []
            if i not in handoffs and xy is not None and holder in (None, uid):
                path.append((t, xy, holder == uid))
                named = holder == uid
            previous = t
        if len(path) >= 4:
            yield uid, path


def _supported(path, start, end):
    """Only bridge short naming gaps on an uninterrupted visual track."""
    active = [p for p in path if start <= p[0] <= end]
    groups = []
    for i, (t, _, confirmed) in enumerate(active):
        if confirmed:
            if not groups or t - active[groups[-1][-1]][0] > 2100:
                groups.append([])
            groups[-1].append(i)
    for ids in groups:
        if len(ids) < 4:
            continue
        a, b = ids[0], ids[-1]
        if a > 0 and active[a][0] - active[a - 1][0] <= 210:
            a -= 1
        if b + 1 < len(active) and active[b + 1][0] - active[b][0] <= 210:
            b += 1
        if len(ids) >= 0.6 * (b - a + 1) and active[b][0] - active[a][0] >= 580:
            yield active[a : b + 1]


def _smooth(track):
    # Local triangular smoothing damps one-pixel flicker without crossing gaps.
    for i, (t, _) in enumerate(track):
        neighbors = track[max(0, i - 1) : i + 2]
        weights = [max(0, 1 - abs(q - t) / 390) for q, _ in neighbors]
        yield (
            t,
            [
                sum(w * p[d] for w, (_, p) in zip(weights, neighbors)) / sum(weights)
                for d in (0, 1)
            ],
        )


def _between(points, t):
    j = bisect_right(points, t, key=lambda p: p[0])
    if j == len(points):
        return points[-1][1]
    a, x = points[j - 1]
    b, y = points[j]
    return [r + (s - r) * (t - a) / (b - a) for r, s in zip(x, y)]


def _weak(p):
    if (
        p.get("observation_ids")
        or p.get("identity_conflict")
        or p.get("rejected_observation_ids")
        or protected_player(p)
    ):
        return False
    if p.get("position") is None:
        return p.get("identity_status") in (None, "unassigned", "ambiguous") and p.get(
            "method"
        ) in (None, "unsupported_identity_prior", "expired_observer_prior")
    return p.get("identity_status") == "ambiguous" and (
        p.get("method"),
        p.get("position_source"),
    ) in (("v2_last_or_next_location", "prior_only"), ("v2_bracket", "interpolated"))


def _competing(evidence, ticks, times, target, uid, knots):
    # A moving ability can briefly look like its owner's portrait. Discount
    # one isolated vote only between close, independently named markers.
    confirmed = [t for t, _, named in knots if named]
    last = None
    for i, q in target.items():
        for d in ticks.get(times[i], ()):
            p = d.get("center_plot")
            score = d.get("visual_identity_scores", {}).get(uid, 0)
            if (
                valid_point(p)
                and dist(p, q) > 5
                and d.get("detector_score", 0) >= 0.4
                and score >= 0.65
                and evidence.allows(times[i], d.get("detection_id"), uid)
            ):
                t = times[i]
                j = bisect_left(confirmed, t)
                if (
                    score >= 0.9
                    or j == 0
                    or j == len(confirmed)
                    or t - confirmed[j - 1] > 250
                    or confirmed[j] - t > 250
                    or (last is not None and 0 < t - last <= 500)
                ):
                    return True
                last = t
    return False


def _fit(surface, times, target, original, a, b, lo, hi):
    # Join fixed neighbors gently. Check the entire path including the joins.
    anchors = [i for i in (a, b) if i < lo or i > hi]
    for ramp in (320, 550, 900, 1400):
        positions = []
        for i in range(a, b + 1):
            if i not in target:
                positions.append(original(i))
                continue
            p = target[i]
            for side in anchors:
                q = original(side)
                dt = abs(times[i] - times[side])
                w = min(1, dt / ramp, 0.005 * dt / max(0.001, dist(p, q)))
                if w < 1:
                    p = [x + w * (y - x) for x, y in zip(q, p)]
            positions.append(p)
        result = _repair(surface, times[a : b + 1], positions)
        if result:
            return result


def _interval(times, knots, lower, upper, original, connected):
    """Attach close known endpoints or taper through existing estimates only."""
    track = [(t, p) for t, p, _ in knots]
    core = [bisect_left(times, t) for t in (track[0][0], track[-1][0])]
    edges = core.copy()
    for side, step, limit in ((0, -1, lower), (1, 1, upper)):
        k = core[side]
        end = limit + step
        if (
            k != limit
            and 0 <= end < len(times)
            and connected(max(limit, end))
            and abs(times[k] - times[end]) <= 225
            and original(end)
            and dist(original(end), track[0 if side == 0 else -1][1]) <= 1.5
            and all(original(i) is None for i in range(k + step, end, step))
        ):
            track.insert(0 if side == 0 else len(track), (times[end], original(end)))
            core[side] = edges[side] = limit
        else:
            i = k
            while (
                i != limit
                and original(i)
                and original(i + step)
                and abs(times[k] - times[i + step]) <= 1200
            ):
                i += step
            edges[side] = i
    lo, hi = edges
    a = lo - int(lo > 0 and connected(lo) and original(lo - 1) is not None)
    b = hi + int(
        hi + 1 < len(times) and connected(hi + 1) and original(hi + 1) is not None
    )
    # The taper has no new observations. Its endpoints are the previous
    # position and the smoothed estimate at the edge of direct support.
    curve = list(_smooth(track))
    if lo < core[0]:
        curve.insert(0, (times[a], original(a)))
    if hi > core[1]:
        curve.append((times[b], original(b)))
    return a, b, lo, hi, {i: _between(curve, times[i]) for i in range(lo, hi + 1)}


def proposals(raw, route, source, *, previous, carrier):
    """Return optional estimates after reserving all earlier review slots."""
    frames = route["frames"]
    roster, rows, times, observations, _ = _grid(raw, route, source)
    reg = source["registration"]
    if (
        raw.get("minimap_team_uid") is not None
        or not frames
        or carrier.round_uid != frames[0]["round_uid"]
        or carrier.media_sha256 != source["media_sha256"]
        or tuple(reg["rect"]) != carrier.rect
        or reg["native_size"] != [1280, 720]
        or source.get("hud_card_profile") != "name_over_hp"
        or source["roster"] != raw["roster"]
        or [t for t, _, _ in carrier.readings] != sample_times(raw)
        or any(
            (k is not None and k not in roster)
            or (xy is not None and not valid_point(xy))
            for _, k, xy in carrier.readings
        )
    ):
        raise ValueError("Unmatched carrier readings")
    tracks = list(_tracks(carrier.readings))
    if not tracks:
        return []
    ev = portrait_evidence(raw)
    ticks = {o["video_ms"]: o["detections"] for o in observations}
    reserved = {
        (w["player_uid"], p["video_ms"]): p["position"]
        for w in previous["accepted"]
        for p in w["points"]
    }
    surface = None
    results = []
    for uid, track in tracks:
        start = bisect_left(times, track[0][0] - 1500)
        stop = bisect_right(times, track[-1][0] + 1500)

        def original(i):
            return reserved.get((uid, times[i]), rows[i][uid].get("position"))

        def connected(i):
            return (
                valid_minimap_frame(frames[i - 1])
                and valid_minimap_frame(frames[i])
                and not _breaks(frames, uid, i - 1, i)
                and not _breaks(raw["frames"], uid, i - 1, i)
            )

        def eligible(i):
            p = rows[i][uid]
            return (
                valid_minimap_frame(frames[i])
                and (uid, times[i]) not in reserved
                and p.get("life_state") in ("alive", "unknown")
                and _weak(p)
                and all(
                    _weak(q)
                    for q in raw["frames"][i]["players"]
                    if q["player_uid"] == uid
                )
            )

        for ok, group in groupby(range(start, stop), eligible):
            if not ok:
                continue
            indices = list(group)
            left, right = indices[0], indices[-1]
            for knots in _supported(track, times[left], times[right]):
                a, b, lo, hi, target = _interval(
                    times, knots, left, right, original, connected
                )
                if (
                    any(
                        times[lo] <= t <= times[hi] and name not in (None, uid)
                        for t, name, _ in carrier.readings
                    )
                    or ev.blocked(times[a], times[b])
                    or uid in relocated_players(raw, times[a], times[b])
                    or not _continuous(frames, rows, [uid], a, b)
                    or any(protected_player(rows[i][uid]) for i in range(a, b + 1))
                    or not native_window(
                        raw,
                        rows,
                        [uid],
                        a,
                        b,
                        target=uid,
                        output=(times[lo], times[hi]),
                    )
                    or _breaks(frames, uid, a, b)
                    or _breaks(raw["frames"], uid, a, b)
                    or all(
                        original(i) and dist(original(i), q) < 1.45
                        for i, q in target.items()
                    )
                    or _competing(ev, ticks, times, target, uid, knots)
                ):
                    continue
                if surface is None:
                    surface = load(source, frames)
                    if surface is None:
                        return []
                fit = _fit(surface, times, target, original, a, b, lo, hi)
                if not fit:
                    continue
                xy, repairs = fit
                results.append(
                    dict(
                        player_uid=uid,
                        rule="carrier_path",
                        start_ms=times[lo],
                        end_ms=times[hi],
                        marker_ms=[t for t, _, _ in knots],
                        named_ms=[t for t, _, hit in knots if hit],
                        repaired_steps=repairs,
                        points=[
                            dict(video_ms=times[i], position=xy[i - a]) for i in target
                        ],
                    )
                )
    return _independent(results, times)


def _breaks(frames, uid, a, b):
    # V2 also marks absence itself as a break. This is the only marker we
    # may bridge. Never erase a break from the underlying capture.
    for i in range(a + 1, b + 1):
        p = next(q for q in frames[i]["players"] if q["player_uid"] == uid)
        if p.get("boundary_reason") or (
            p.get("break_before") and (p.get("position") is not None or not _weak(p))
        ):
            return True
    return False


def _independent(results, times):
    # Separate fits cannot guarantee a safe join if both change adjacent
    # frames. Withhold both rather than relying on proposal ordering.
    by_uid = {}
    marker_owner = {}
    conflicts = set()
    for i, w in enumerate(results):
        by_uid.setdefault(w["player_uid"], []).append((w["start_ms"], w["end_ms"], i))
        for t in w.get("marker_ms", ()):
            other = marker_owner.setdefault(t, i)
            if i != other:
                conflicts.update((i, other))
    for windows in by_uid.values():
        for (_, end, i), (start, _, j) in combinations(sorted(windows), 2):
            if bisect_left(times, start) <= bisect_left(times, end) + 1:
                conflicts.update((i, j))
    return [w for i, w in enumerate(results) if i not in conflicts]
