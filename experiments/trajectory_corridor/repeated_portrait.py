"""Identify short, physically impossible detours onto repeated image texture."""

from collections import Counter
from itertools import groupby
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_surface_evidence import _ordinary
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed
from .physical_paths import _bad, _SPEED
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .surface_companion import _witness, _identity_vote
from .weak_observation import _grid


def _stripe(tick, uid, evidence, row, axis):
    # Require several distinct locations voting for the very same face.
    t = tick["video_ms"]
    ids = row[uid]["observation_ids"]
    claimed = {
        oid for q, p in row.items() if q != uid for oid in p.get("observation_ids", ())
    }
    detections = [
        d
        for d in tick["detections"]
        if d["detection_id"] not in claimed
        and _ordinary(d)
        and d.get("visual_team_uid") == evidence.teams[uid]
        and evidence.allows(t, d["detection_id"], uid)
        and _identity_vote(d, uid) >= 0.65
    ]
    if len(detections) < 4:
        return False
    for d in detections:
        low = d["center_plot"][axis]
        band = [q for q in detections if low <= q["center_plot"][axis] <= low + 1]
        if not any(q["detection_id"] in ids for q in band):
            continue
        distinct = []
        for x in sorted(q["center_plot"][1 - axis] for q in band):
            if not distinct or x - distinct[-1] >= 1:
                distinct.append(x)
        if len(distinct) >= 4 and distinct[-1] - distinct[0] >= 8:
            return True
    return False


def _bursts(rows, times, uid, observations, evidence):
    # Find a fast departure and a return. Only the detached observations
    # between these two real anchors may be attributed to a stripe.
    observed = [i for i, row in enumerate(rows) if _observed(row[uid])]

    def pos(i):
        return rows[i][uid]["position"]

    for axis in (0, 1):

        def same_band(k):
            if k == 0:
                return False
            a, b = observed[k - 1 : k + 1]
            return times[b] - times[a] <= 300 and abs(pos(a)[axis] - pos(b)[axis]) <= 1

        for match, group in groupby(range(len(observed)), same_band):
            if not match:
                continue
            indices = list(group)
            first, last = indices[0] - 1, indices[-1]
            if not first or last + 1 >= len(observed) or last - first < 2:
                continue
            a, b = observed[first - 1], observed[last + 1]
            m, n = observed[first], observed[last]
            if not (
                200 <= times[n] - times[m] <= 1500
                and times[b] - times[a] <= 3500
                and dist(pos(a), pos(m)) > max(8, 2 + _SPEED * (times[m] - times[a]))
                and dist(pos(n), pos(b)) > 8
                and dist(pos(a), pos(b)) <= _SPEED * (times[b] - times[a])
            ):
                continue
            band = observed[first : last + 1]
            if max(abs(pos(i)[axis] - pos(m)[axis]) for i in band) > 1.25:
                continue
            if not all(
                rows[i][uid].get("method")
                in ("v2_track_assignment", "v2_bracket", "v2_registered_edge_approach")
                and valid_point(pos(i))
                and not rows[i][uid].get("identity_conflict")
                for i in range(a + 1, b)
            ):
                continue
            if not all(
                all(
                    evidence.allows(times[i], oid, uid)
                    and not any(
                        oid in p.get("observation_ids", ())
                        for q, p in rows[i].items()
                        if q != uid
                    )
                    and _ordinary(evidence.detection(times[i], oid))
                    and dist(evidence.detection(times[i], oid)["center_plot"], pos(i))
                    <= 1
                    for oid in rows[i][uid]["observation_ids"]
                )
                for i in band
            ):
                continue
            votes = [
                times[i]
                for i in band
                if _stripe(
                    observations[times[i]],
                    uid,
                    evidence,
                    rows[i],
                    axis,
                )
            ]
            if len(votes) >= 3 and votes[-1] - votes[0] >= 150:
                yield a, b


def _guide(rows, times, evidence, uid, a, b, xy):
    # The teammate must be tracked independently throughout the detour.
    matches = []
    for g, team in evidence.teams.items():
        if g == uid or team != evidence.teams[uid]:
            continue
        stamps = []
        for i, point in enumerate(xy, a):
            p = rows[i][g]
            if (
                not valid_point(p.get("position"))
                or dist(p["position"], point) > 3.5
                or p.get("identity_conflict")
            ):
                break
            if _observed(p) and _witness(rows, times, evidence, g, i, 1) == i:
                stamps.append(times[i])
        else:
            if len(stamps) >= (times[b] - times[a]) / 150 and all(
                y - x <= 350 for x, y in zip([times[a], *stamps], [*stamps, times[b]])
            ):
                matches.append(g)
    return matches[0] if len(matches) == 1 else None


def proposals(raw, route, source):
    frames = route["frames"]
    if (
        not frames
        or raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, stamps = _grid(raw, route, source)
    # Avoid building the full evidence index for ordinary captures.
    repeated = Counter()
    for tick in ticks:
        votes = Counter(
            u
            for d in tick["detections"]
            for u, v in d.get("visual_identity_scores", {}).items()
            if v >= 0.65
        )
        repeated.update(u for u, n in votes.items() if n >= 4)
    if not any(n >= 3 for n in repeated.values()):
        return []
    observations = dict(zip(stamps, ticks))
    evidence = portrait_evidence(raw)
    result = []
    for uid, p in roster.items():
        if (
            repeated[uid] < 3
            or not p.get("team_uid")
            or not p.get("agent")
            or teleport_agent(p["agent"])
        ):
            continue
        for a, b in _bursts(rows, times, uid, observations, evidence):
            lo = _witness(rows, times, evidence, uid, a, -1)
            hi = _witness(rows, times, evidence, uid, b, 1)
            if (
                lo is None
                or hi is None
                or evidence.blocked(times[lo], times[hi])
                or not all(valid_minimap_frame(f) for f in frames[lo : hi + 1])
            ):
                continue
            if any(
                not all(
                    evidence.allows(times[i], oid, uid)
                    for oid in rows[i][uid]["observation_ids"]
                )
                for i in (a, b)
            ):
                continue
            start, end = times[a], times[b]
            left, right = rows[a][uid]["position"], rows[b][uid]["position"]
            xy = [
                [x + (y - x) * (t - start) / (end - start) for x, y in zip(left, right)]
                for t in times[a : b + 1]
            ]
            guide = _guide(rows, times, evidence, uid, a, b, xy)
            if guide is None:
                continue
            actors = {uid, guide}
            if (
                relocated_players(raw, times[lo], times[hi]) & actors
                or not _continuous(frames, rows, actors, lo, hi)
                or not native_window(
                    raw,
                    rows,
                    actors,
                    lo,
                    hi,
                    target=uid,
                    output=(times[a + 1], times[b - 1]),
                )
                or any(
                    protected_player(rows[i][g])
                    for i in range(lo, hi + 1)
                    for g in actors
                )
            ):
                continue
            surface = load(source, frames)
            if surface is None or _bad(surface, times[a : b + 1], xy):
                continue
            result.append(
                dict(
                    player_uid=uid,
                    guide=guide,
                    start_ms=start,
                    end_ms=end,
                    reason="repeated_portrait_on_texture",
                    points=[
                        dict(video_ms=t, position=q)
                        for t, q in zip(times[a + 1 : b], xy[1:-1])
                    ],
                )
            )
    return result
