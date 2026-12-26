"""Estimate an unlocated portrait between its last supported contact and a shot edge.

A lone tracked assignment normally loses its prior after MAX_SAMPLE_GAP. Confirm
it from the observed side, then follow a uniquely touching teammate only while
its center is measured. The retained prior and the guide keep their positions.
"""

from itertools import groupby
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_v2 import MAX_OBSERVER_PRIOR_MS, MAX_SAMPLE_GAP

from . import companion_prior as contact
from .mirrored_brackets import _continuous, _observed
from .physical_paths import _repair, _SPEED
from .portal_return import _owned
from .surface_companion import _identity_vote
from .recovery_guards import native_window, portrait_evidence, relocated_players
from .weak_observation import _grid


def _gaps(rows, times, live, uid):
    def blank(i):
        return live[i] and rows[i][uid].get("method") == "unsupported_identity_prior"

    for missing, group in groupby(range(len(rows)), blank):
        if not missing:
            continue
        ids = list(group)
        lo, hi = ids[0], ids[-1]
        # Walk away from the shot edge through the short, retained prior.
        if lo == 0 or not live[lo - 1]:
            step, edge, tip = 1, lo, hi + 1
        elif hi + 1 == len(rows) or not live[hi + 1]:
            step, edge, tip = -1, hi, lo - 1
        else:
            continue
        k = tip
        while 0 <= k < len(rows) and live[k]:
            if rows[k][uid].get("method") != "v2_last_or_next_location":
                p = rows[k][uid]
                if (
                    k != tip
                    and _observed(p)
                    and p.get("identity_status") == "assigned"
                    and p.get("position_source") == "tracked"
                    and p.get("identity_support_ids") == p["observation_ids"]
                    and abs(times[k] - times[edge]) <= MAX_OBSERVER_PRIOR_MS
                    and abs(times[k] - times[tip]) <= MAX_SAMPLE_GAP
                    and abs(times[k] - times[tip - step]) > MAX_SAMPLE_GAP
                    and all(
                        q.get("position_source") == "prior_only"
                        and q.get("identity_status") == "ambiguous"
                        and not q.get("observation_ids")
                        and q.get("support_ids") == p["observation_ids"]
                        and q.get("position") == p["position"]
                        for q in (rows[i][uid] for i in range(tip, k, step))
                    )
                ):
                    yield lo, hi, edge, tip, k, step
                break
            k += step


def _empty(p):
    return (
        p.get("position") is None
        and p.get("identity_status") == "unassigned"
        and not p.get("observation_ids")
        and not p.get("identity_conflict")
        and not p.get("rejected_observation_ids")
        and not p.get("position_candidates")
        and not p.get("boundary_reason")
        and not protected_player(p)
    )


def _safe(raw, fs, rows, times, uid, guide, ev, reserved, gap, witness):
    lo, hi, edge, tip, anchor, step = gap
    # V2 marks every withheld row as a break. Only the blank rows can
    # carry these markers. Check both life timelines across the entire run.
    a, b = sorted((edge, witness))
    if (
        uid in relocated_players(raw, times[a], times[b])
        or not _continuous(fs, rows, [uid], a, b)
        or not native_window(
            raw, rows, {uid}, a, b, target=uid, output=(times[lo], times[hi])
        )
    ):
        return False
    for i in range(edge, anchor, step):
        native = next(p for p in raw["frames"][i]["players"] if p["player_uid"] == uid)
        if (
            (uid, times[i]) in reserved
            or not _empty(native)
            or (lo <= i <= hi and not _empty(rows[i][uid]))
        ):
            return False
    for u, start, end in ((uid, tip, witness), (guide, edge, anchor)):
        x, y = sorted((start, end))
        if not contact._safe(
            raw, fs, rows, times, {u}, x, y, ev, reserved, uid, lo, hi
        ):
            return False
    return True


def _estimate(surface, times, path, edge, tip, origin):
    # The first step has to join the unchanged prior. Limit the initial
    # displacement, then rely on the moving guide and repair the full path.
    a, b = sorted((edge, tip))
    coords = []
    for i in range(a, b + 1):
        dt = abs(times[i] - times[tip])
        weight = min(1, dt / 600, 0.005 * dt / max(0.001, dist(origin, path[i])))
        coords.append([x + weight * (y - x) for x, y in zip(origin, path[i])])
    fit = _repair(surface, times[a : b + 1], coords)
    if not fit:
        return
    xy, repairs = fit
    points = [
        dict(video_ms=times[i], position=xy[i - a]) for i in range(a, b + 1) if i != tip
    ]
    if a == edge:
        points[0]["break_before"] = True
    return points, repairs


def proposals(raw, route, source, *, previous):
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    frames = route["frames"]
    live = list(map(valid_minimap_frame, frames))
    ticks = {t["video_ms"]: t for t in observations}
    reserved = {
        (w["player_uid"], p["video_ms"])
        for group in ("accepted", "conflicts")
        for w in previous.get(group, ())
        for p in w["points"]
    }
    out = []
    ev = surface = None
    for uid, player in roster.items():
        if not player.get("agent") or not player.get("team_uid"):
            continue
        for gap in _gaps(rows, times, live, uid):
            lo, hi, edge, tip, anchor, step = gap
            if ev is None:
                ev = portrait_evidence(raw)
            # Other estimates can invalidate which teammate was closest.
            if any(
                (q, times[anchor]) in reserved
                for q in roster
                if ev.teams[q] == ev.teams[uid]
            ):
                continue
            det = _owned(rows[anchor], times[anchor], uid, ev)
            if not det or _identity_vote(det, uid) < 0.5:
                continue
            guide = contact._guide(rows[anchor], uid, ev.teams)
            if guide is None or not roster[guide].get("agent"):
                continue
            witness = contact._confirmation(rows, times, uid, anchor, step, ev)
            if witness is None or abs(times[witness] - times[anchor]) > MAX_SAMPLE_GAP:
                continue
            confirmation = rows[witness][uid]
            if confirmation.get("identity_status") != "assigned" or dist(
                rows[anchor][uid]["position"], confirmation["position"]
            ) > 1 + _SPEED * abs(times[witness] - times[anchor]):
                continue
            if not _safe(
                raw, frames, rows, times, uid, guide, ev, reserved, gap, witness
            ):
                continue
            a, b = sorted((edge, anchor))
            path = contact._track(rows, times, ticks, uid, guide, a, b, anchor, ev)
            origin = rows[tip][uid]["position"]
            if not path or dist(origin, path[tip]) > contact._CONTACT:
                continue
            if surface is None:
                surface = load(source, frames)
                if surface is None:
                    return []
            fit = _estimate(surface, times, path, edge, tip, origin)
            if not fit:
                continue
            points, repairs = fit
            out.append(
                dict(
                    player_uid=uid,
                    guide_uid=guide,
                    start_ms=times[lo],
                    end_ms=times[hi],
                    anchor_ms=times[anchor],
                    witness_ms=times[witness],
                    reason="unlocated_companion_at_shot_edge",
                    repaired_edges=repairs,
                    points=points,
                )
            )
    return out
