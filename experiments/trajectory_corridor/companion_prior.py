"""Bound a one-sided position estimate using a moving teammate.

A single observed anchor does not say whether an obscured player moved with
a nearby portrait or stayed behind. Keep both hypotheses and estimate their
midpoint only while the guide is visible. Never assign its observations to
the missing player.
"""

from itertools import groupby, pairwise
from math import dist
from statistics import mean

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous, _observed
from .physical_paths import _repair
from .portal_return import _owned
from .recovery_guards import (
    exclusive_guide,
    native_window,
    portrait_evidence,
    relocated_players,
)
from .surface_companion import _identity_vote
from .weak_observation import _grid

_CONTACT = 3.25


def _runs(frames, rows, times, uid):
    def prior(i):
        p = rows[i][uid]
        return (
            valid_minimap_frame(frames[i])
            and p.get("method") == "v2_last_or_next_location"
            and p.get("position_source") == "prior_only"
        )

    for eligible, group in groupby(range(len(times)), prior):
        if not eligible:
            continue
        indices = list(group)
        lo, hi = indices[0], indices[-1]
        if not 600 <= times[hi] - times[lo] <= 5200:
            continue
        anchors = [
            i
            for i in (lo - 1, hi + 1)
            if 0 <= i < len(times)
            and valid_minimap_frame(frames[i])
            and _observed(rows[i][uid])
        ]
        if len(anchors) != 1:
            continue
        anchor = anchors[0]
        other = hi + 1 if anchor < lo else lo - 1
        # Never introduce a discontinuity with a neighboring solved position.
        if (
            0 <= other < len(times)
            and valid_minimap_frame(frames[other])
            and rows[other][uid].get("position") is not None
        ):
            continue
        tip = rows[anchor][uid]
        if all(
            not p.get("observation_ids")
            and p.get("identity_status") == "ambiguous"
            and p.get("position") == tip["position"]
            and p.get("support_ids") == tip["observation_ids"]
            for p in (rows[i][uid] for i in indices)
        ):
            yield lo, hi, anchor


def _reserved(previous):
    return {
        (w["player_uid"], p["video_ms"])
        for group in ("accepted", "conflicts")
        for w in previous.get(group, ())
        for p in w["points"]
    }


def _guide(row, uid, teams, reserved, stamp):
    # An edited teammate can change which portrait is closest at contact.
    if any((u, stamp) in reserved for u in row if teams[u] == teams[uid]):
        return
    # Require a clear nearest neighbor at contact. A crowded tie is unsafe
    # even if only one of the neighbors passes the later tracking checks.
    close = sorted(
        (dist(row[uid]["position"], p["position"]), u)
        for u, p in row.items()
        if u != uid and teams[u] == teams[uid] and valid_point(p.get("position"))
    )
    if (
        close
        and close[0][0] <= _CONTACT
        and (
            len(close) == 1
            or (close[1][0] > _CONTACT and close[1][0] - close[0][0] >= 0.5)
        )
    ):
        return close[0][1]


def _confirmation(rows, times, uid, anchor, step, ev):
    """Confirm identity on the observed side, up to 800 ms from contact."""
    hits = []
    for i in range(anchor, len(rows) if step > 0 else -1, step):
        if abs(times[i] - times[anchor]) > 800:
            break
        if i != anchor:
            right = max(i, i - step)
            p = rows[right][uid]
            if p.get("break_before") or p.get("boundary_reason"):
                break
        d = _owned(rows[i], times[i], uid, ev)
        if i == anchor and not d:
            return
        if d and _identity_vote(d, uid) >= 0.5:
            hits.append(i)
            if len(hits) >= 2:
                return i


def _safe(raw, frames, rows, times, actors, a, b, ev, reserved, uid, lo, hi):
    if (
        actors.intersection(relocated_players(raw, times[a], times[b]))
        or ev.blocked(times[a], times[b])
        or not _continuous(frames, rows, actors, a, b)
        or not native_window(
            raw, rows, actors, a, b, target=uid, output=(times[lo], times[hi])
        )
    ):
        return False
    for i in range(a, b + 1):
        native = {p["player_uid"]: p for p in raw["frames"][i]["players"]}
        for u in actors:
            p, original = rows[i][u], native[u]
            if (
                (u, times[i]) in reserved
                or protected_player(p)
                or not exclusive_guide(raw, rows[i], i, u, ev)
                or p.get("life_segment_id") != original.get("life_segment_id")
                or (
                    i > a
                    and any(
                        q.get("break_before") or q.get("boundary_reason")
                        for q in (p, original)
                    )
                )
            ):
                return False
            # A V2 prior or bracket can hide a native measurement. The guide
            # and witnesses are read-only and can have multiple valid detections.
            if (
                u == uid
                and lo <= i <= hi
                and (
                    original.get("observation_ids")
                    or original.get("position_source") in ("observed", "tracked")
                    or original.get("identity_status") == "assigned"
                )
            ):
                return False
    return True


def _track(rows, times, ticks, uid, guide, a, b, anchor, ev):
    seen = []
    strong = count = 0
    for i in range(a, b + 1):
        p = rows[i][guide]
        pos = p.get("position")
        if not valid_point(pos):
            return
        tick = ticks.get(times[i])
        if tick is None:
            continue
        count += 1
        if _observed(p):
            seen.append(i)
            det = _owned(rows[i], times[i], guide, ev)
            if det and _identity_vote(det, guide) >= 0.5:
                strong += 1
        if i == anchor:
            continue
        for d in tick["detections"]:
            if (
                d.get("visual_identity_scores", {}).get(uid, 0) > 0.2
                and ev.allows(times[i], d["detection_id"], uid)
                and (
                    not valid_point(d.get("center_plot"))
                    or dist(pos, d["center_plot"]) > 5
                )
            ):
                return
    if (
        strong < 3
        or len(seen) < 0.6 * count
        or times[seen[0]] - times[a] > 200
        or times[b] - times[seen[-1]] > 200
        or any(times[j] - times[i] > 500 for i, j in pairwise(seen))
    ):
        return
    # Only use measured centers. Dropout tails never borrow another prior.
    path = {}
    for first, last in pairwise([a, *seen, b]):
        x = rows[max(first, seen[0])][guide]["position"]
        y = rows[min(last, seen[-1])][guide]["position"]
        dt = times[last] - times[first]
        if dist(x, y) > 1.5 + 0.008 * dt:
            return
        for i in range(first, last + 1):
            weight = (times[i] - times[first]) / dt if dt else 0
            path[i] = [p + weight * (q - p) for p, q in zip(x, y)]
    if (
        dist(path[anchor], rows[anchor][uid]["position"]) <= _CONTACT
        and max(dist(path[anchor], p) for p in path.values()) >= 1.5
    ):
        return path


def _estimate(surface, times, path, anchor, root, a, b):
    positions = []
    for i in range(a, b + 1):
        # A short centered smoother attenuates small detector jitter.
        neighborhood = [
            path[k]
            for k in range(max(a, i - 4), min(b, i + 4) + 1)
            if abs(times[k] - times[i]) <= 110
        ]
        xy = [mean(column) for column in zip(*neighborhood)]
        dt = abs(times[i] - times[anchor])
        # Ramp from zero displacement over half a second, also limiting
        # radial speed when the two centers separate rapidly.
        w = min(0.5, dt / 1000, 0.005 * dt / max(0.001, dist(root, xy)))
        positions.append([x + w * (y - x) for x, y in zip(root, xy)])
    return _repair(surface, times[a : b + 1], positions)


def proposals(raw, route, source, *, previous):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    frames = route["frames"]
    ev = portrait_evidence(raw)
    ticks = {tick["video_ms"]: tick for tick in observations}
    reserved = _reserved(previous)
    out = []
    surface = None
    for uid, r in roster.items():
        if not r.get("team_uid") or not r.get("agent"):
            continue
        for lo, hi, anchor in _runs(frames, rows, times, uid):
            if any(
                0 <= i < len(times) and (uid, times[i]) in reserved
                for i in (lo - 1, hi + 1)
            ):
                continue
            guide = _guide(rows[anchor], uid, ev.teams, reserved, times[anchor])
            if guide is None or not roster[guide].get("agent"):
                continue
            step = -1 if anchor < lo else 1
            witness = _confirmation(rows, times, uid, anchor, step, ev)
            if witness is None:
                continue
            a, b = min(lo, anchor), max(hi, anchor)
            if not _safe(
                raw, frames, rows, times, {guide}, a, b, ev, reserved, uid, lo, hi
            ) or not _safe(
                raw,
                frames,
                rows,
                times,
                {uid},
                min(a, witness),
                max(b, witness),
                ev,
                reserved,
                uid,
                lo,
                hi,
            ):
                continue
            path = _track(rows, times, ticks, uid, guide, a, b, anchor, ev)
            if not path:
                continue
            if surface is None:
                surface = load(source, frames)
                if surface is None:
                    return []
            root = rows[anchor][uid]["position"]
            fit = _estimate(surface, times, path, anchor, root, a, b)
            if not fit:
                continue
            xy, repairs = fit
            out.append(
                dict(
                    player_uid=uid,
                    guide_uid=guide,
                    start_ms=times[lo],
                    end_ms=times[hi],
                    anchor_ms=times[anchor],
                    witness_ms=times[witness],
                    repaired_edges=repairs,
                    reason="moving_companion_at_prior_anchor",
                    points=[
                        dict(video_ms=times[i], position=xy[i - a])
                        for i in range(lo, hi + 1)
                    ],
                )
            )
    return out
