"""Review an ambiguous excursion while the original portrait stays visible."""

from collections import Counter
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_route_surface import load
from src.vod_enrichment.trajectory_team_paths import carrier_conflict, valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .companion_prior import _reserved, _safe
from .mirrored_brackets import _observed
from .physical_paths import _bad, _SPEED
from .portal_return import _owned
from .recovery_guards import portrait_evidence
from .surface_companion import _identity_vote
from .weak_observation import _grid


def _windows(rows, times, uid):
    """Two fast transitions out and back, with fixed observed endpoints."""
    anchors = [i for i, row in enumerate(rows) if _observed(row[uid])]
    jumps = []
    for i, j in pairwise(anchors):
        elapsed = times[j] - times[i]
        if elapsed <= 1400 and dist(
            rows[i][uid]["position"], rows[j][uid]["position"]
        ) > max(3.5, _SPEED * elapsed):
            jumps.append((i, j))
    for (a, m), (n, b) in pairwise(jumps):
        if not 300 <= times[n] - times[m] <= 3000:
            continue
        left, right = rows[a][uid], rows[b][uid]
        if any(p.get("position_source") != "observed" for p in (left, right)):
            continue
        if dist(left["position"], right["position"]) > 1:
            continue
        if all(
            p.get("identity_status") == "ambiguous"
            and valid_point(p.get("position"))
            and (
                (p.get("position_source") == "tracked" and _observed(p))
                or (
                    p.get("position_source") == "interpolated"
                    and p.get("method") == "v2_bracket"
                    and not p.get("observation_ids")
                )
            )
            for p in (row[uid] for row in rows[a + 1 : b])
        ):
            yield a, m, n, b


def _contact(raw, rows, times, ev, uid, a, m, n, b, owners, reviewed):
    """A teammate occupied the landing site just before the excursion."""
    left, tip, tail, right = (rows[i][uid]["position"] for i in (a, m, n, b))
    dot = sum((x - y) * (z - w) for x, y, z, w in zip(tip, left, tail, right))
    if dot < 0.6 * dist(left, tip) * dist(right, tail):
        return None
    for i in range(m - 1, a - 1, -1):
        if times[m] - times[i] > 600:
            break
        for v, p in rows[i].items():
            if (
                v != uid
                and ev.teams[v] == ev.teams[uid]
                and any(
                    q["player_uid"] == v and q.get("life_state") == "alive"
                    for q in raw["frames"][i]["players"]
                )
                and p.get("identity_status") == "assigned"
                and p.get("life_state") == "alive"
                and (d := _owned(rows[i], times[i], v, ev))
                and not d.get("shared_uids")
                and d["detection_id"] not in reviewed
                and owners[d["detection_id"]] == {v}
                and dist(p["position"], tip) <= 2
            ):
                return v
    return None


def _support(ticks, uid, ev, claimed, xy, stamps):
    """Only independent strong readings of a single stationary portrait count."""
    support = []
    for t in stamps[1:-1]:
        tick = ticks.get(t)
        if not tick:
            continue
        candidates = []
        for d in tick["detections"]:
            if (
                d.get("visual_team_uid") == ev.teams[uid]
                and valid_point(d.get("center_plot"))
                and dist(xy[t], d["center_plot"]) <= 1.25
                and 0.65 <= d.get("detector_score", 0) <= 1
            ):
                candidates.append(d)
        if len(candidates) != 1:
            continue
        d = candidates[0]
        oid = d["detection_id"]
        if (
            oid
            and oid not in claimed
            and ev.allows(t, oid, uid)
            and not any(
                d.get(k)
                for k in (
                    "named_pov_evidence",
                    "shared_uids",
                    "mirror_candidate",
                    "casualty_evidence",
                )
            )
            and _identity_vote(d, uid) >= 0.8
        ):
            support.append((t, oid))
    count = sum(t in ticks for t in stamps[1:-1])
    if len(support) < max(4, 0.7 * count):
        return []
    knots = [stamps[0], *(t for t, _ in support), stamps[-1]]
    return support if max(b - a for a, b in pairwise(knots)) <= 250 else []


def proposals(raw, route, source, *, previous):
    """Return position-only hypotheses. Never rewrite detections or identities."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, observations, _ = _grid(raw, route, source)
    windows = [
        (uid, *span)
        for uid, p in roster.items()
        if p.get("team_uid") and p.get("agent") and not teleport_agent(p["agent"])
        for span in _windows(rows, times, uid)
    ]
    if not windows:
        return []
    ev = portrait_evidence(raw)
    ticks = {t["video_ms"]: t for t in observations}
    frames = route["frames"]
    reserved = _reserved(previous)
    owners = {}
    for stream in (raw["frames"], frames):
        for frame in stream:
            for p in frame["players"]:
                for key in ("observation_ids", "support_ids", "identity_support_ids"):
                    for oid in p.get(key, ()):
                        owners.setdefault(oid, set()).add(p["player_uid"])
    reviewed = set()
    for group in ("accepted", "conflicts"):
        for w in previous.get(group, ()):
            reviewed.update(w.get("evidence_ids", ()))
            if w.get("rule") == "relocation_destination":
                for ids in w["evidence"].values():
                    reviewed.update(ids)
    claimed = reviewed.union(owners)
    surface = None
    out = []
    uses = Counter()
    for uid, a, m, n, b in windows:
        if not any(rows[i][uid].get("life_state") == "alive" for i in range(a, b + 1)):
            continue
        segments = {ticks[t].get("segment_id") for t in times[a : b + 1] if t in ticks}
        if len(segments) != 1 or not all(
            valid_minimap_frame(f) for f in frames[a : b + 1]
        ):
            continue
        peer = _contact(raw, rows, times, ev, uid, a, m, n, b, owners, reviewed)
        if peer is None:
            continue
        if not _safe(
            raw, frames, rows, times, {uid, peer}, a, b, ev, reserved, uid, a + 1, b - 1
        ):
            continue
        if not all(
            (d := _owned(rows[i], times[i], uid, ev))
            and not d.get("shared_uids")
            and d["detection_id"] not in reviewed
            and _identity_vote(d, uid) >= 0.8
            for i in (a, b)
        ):
            continue
        left, right = rows[a][uid]["position"], rows[b][uid]["position"]
        stamps = times[a : b + 1]
        xy = {
            t: [
                x + (y - x) * (t - stamps[0]) / (stamps[-1] - stamps[0])
                for x, y in zip(left, right)
            ]
            for t in stamps
        }
        support = _support(ticks, uid, ev, claimed, xy, stamps)
        if not support:
            continue
        if surface is None:
            surface = load(source, frames)
        if surface is None or _bad(surface, stamps, list(xy.values())):
            continue
        points = [dict(video_ms=t, position=xy[t]) for t in stamps[1:-1]]
        if carrier_conflict(
            raw, uid, [dict(video_ms=p["video_ms"], replacement=p) for p in points]
        ):
            continue
        ids = [oid for _, oid in support]
        uses.update(ids)
        out.append(
            dict(
                player_uid=uid,
                start_ms=stamps[1],
                end_ms=stamps[-2],
                reason="stationary_return_detections",
                anchor_ms=[stamps[0], stamps[-1]],
                witness_ms=[t for t, _ in support],
                evidence_ids=ids,
                points=points,
            )
        )
    return [w for w in out if all(uses[oid] == 1 for oid in w["evidence_ids"])]
