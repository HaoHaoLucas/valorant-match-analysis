"""Optional evidence for a false last-slot mark and a co-visible enemy mirror.

Only interpolate between simultaneous, independently resolved centres. A
nearby opponent, a shared box or a coloured rim alone cannot create a point.
Uses the caller's frozen minimap observations and verified local video.
"""

from bisect import bisect_left, bisect_right
from itertools import groupby, pairwise
from math import dist
from statistics import median

from .trajectory_prior_paths import _continuous
from .trajectory_static_marks import _visible
from .trajectory_symbol_excursions import retire_measurements
from .trajectory_team_paths import (
    carrier_conflict,
    valid_point,
)
from .trajectory_v2 import SPEED
from .trajectory_slot_evidence import slot_windows
from .trajectory_slot_visual import _patch, crop_reader, distinct_arc, old_rims, rim
from .trajectory_visual_trials import transform

ORIGIN = "mirror-slots"
METHOD = "split_mirror_estimate"


def _plain(d):
    return (
        "pov_uids" not in d
        and not any(
            d.get(k)
            for k in (
                "native_arc_evidence",
                "shared_uids",
                "casualty_evidence",
                "named_pov_evidence",
                "mirror_candidate",
            )
        )
        and bool(d.get("center_px"))
        and valid_point(d.get("center_plot"))
    )


def _trusted(p, det, team):
    uid = p["player_uid"]
    votes = det.get("visual_identity_scores", {})
    return (
        p.get("method") == "v2_track_assignment"
        and p.get("position_source") in ("observed", "tracked")
        and p.get("identity_status") == "assigned"
        and p.get("life_state") == "alive"
        and not p.get("identity_conflict")
        and p.get("observation_ids") == [det["detection_id"]]
        and valid_point(p.get("position"))
        and _plain(det)
        and uid not in det.get("suppressed_uids", ())
        and dist(p["position"], det["center_plot"]) <= 0.5
        and det.get("visual_team_uid") == team
        and det.get("detector_score", 0) >= 0.75
        and votes.get(uid, 0) >= 0.9
        and votes[uid] - max((v for u, v in votes.items() if u != uid), default=0)
        >= 0.04
    )


def _persistent(timeline, slot, mirror_slot, old, rect, rec):
    fs, times, index, teams, obs, ticks, _ = timeline
    who = fs[0]["players"][slot]["player_uid"]
    rival = fs[0]["players"][mirror_slot]["player_uid"]
    seen = []
    simultaneous = []
    post = []
    other = []
    for t in ticks:
        o = obs[t]
        if not _visible(o) or list(o.get("roi_px", ())) != list(rect):
            continue
        f = fs[index[t]]
        p = f["players"][slot]
        q = f["players"][mirror_slot]
        if not _visible(f):
            continue
        marks = [
            v
            for v in o["detections"]
            if _plain(v)
            and dist(v["center_plot"], old) <= 0.5
            and v.get("visual_team_uid") == teams[who]
        ]
        if not marks:
            continue
        seen.append(t)
        if (
            t > rec["end_ms"]
            and p.get("life_state") == "dead"
            and p.get("life_source") == "named_opponent_killfeed"
        ):
            post.append(t)
        for d in o["detections"]:
            if _trusted(p, d, teams[who]) and dist(old, d["center_plot"]) > 15:
                simultaneous.append((t, d))
            if _trusted(q, d, teams[rival]) and dist(old, d["center_plot"]) > 15:
                other.append((t, d))
    rec.update(
        site_ticks=len(seen),
        separate_identity_ticks=len(simultaneous),
        postdeath_ticks=len(post),
    )
    if (
        len(seen) < 30
        or seen[-1] - seen[0] < 10000
        or len(simultaneous) < 8
        or simultaneous[-1][0] - simultaneous[0][0] < 1000
        or len(post) < 12
        or post[-1] - post[0] < 1000
        or len(other) < 5
    ):
        return None

    # Freeze a small sample of independent assigned portraits for rim polarity.
    def sample(rows):
        return (
            [rows[round(i * (len(rows) - 1) / 6)] for i in range(7)]
            if len(rows) >= 7
            else rows
        )

    return [sample(simultaneous), sample(other)]


def _at_tick(frame, o, uid, rival, teams, scale, old):
    """Reject forks before looking at pixels. Never take the rival's own box."""
    peer = next(p for p in frame["players"] if p["player_uid"] == rival)
    measured = [d for d in o["detections"] if _trusted(peer, d, teams[rival])]
    if len(measured) != 1:
        return []
    opposite = measured[0]
    owned = {key for p in frame["players"] for key in p.get("observation_ids", ())}
    available = []
    for d in o["detections"]:
        votes = d.get("visual_identity_scores", {})
        if (
            not _plain(d)
            or d.get("visual_team_uid") not in (None, teams[uid])
            or d.get("detector_score", 0) < 0.75
            or uid in d.get("suppressed_uids", ())
            or votes.get(uid, 0) < 0.45
            or max(votes, key=votes.get) != uid
            or votes[uid] - max((v for u, v in votes.items() if u != uid), default=0)
            < 0.04
            or dist(d["center_plot"], old) < 15
        ):
            continue
        available.append((d, opposite))
    if len(available) != 1:
        return available
    d = available[0][0]
    if d["detection_id"] in owned or d.get("visual_team_uid") is not None:
        return []
    if any(
        other is not d
        and other is not opposite
        and other.get("center_px")
        and other.get("detector_score", 0) >= 0.65
        and dist(other["center_px"], d["center_px"]) * scale < 18
        for other in o["detections"]
    ):
        return []
    delta = dist(opposite["center_px"], d["center_px"]) * scale
    return available if 3 <= delta <= 13.5 else []


def _witness_run(timeline, uid, rival, scale, old, start, stop):
    fs, times, index, teams, obs, ticks, _ = timeline
    selected = []
    for t in ticks[bisect_left(ticks, start) : bisect_right(ticks, stop)]:
        candidates = _at_tick(fs[index[t]], obs[t], uid, rival, teams, scale, old)
        if len(candidates) > 1:
            return []
        selected.append((t, *candidates[0]) if candidates else None)
    runs = [list(g) for ok, g in groupby(selected, key=bool) if ok]
    if len(runs) != 1:
        return []
    hits = runs[0]
    if len(hits) < 4 or hits[-1][0] - hits[0][0] < 180:
        return []
    for (ta, da, _), (tb, db, _) in pairwise(hits):
        if (
            tb - ta > 150
            or obs[ta].get("segment_id") != obs[tb].get("segment_id")
            or dist(da["center_plot"], db["center_plot"]) > SPEED * (tb - ta)
        ):
            return []
    return hits


def _pixels(refs, weak, hits, crops, scale, rec):
    def tile(t, d):
        x, y = d["center_px"]
        return _patch(crops[t][1], (x * scale - 0.5, y * scale - 0.5))

    def ring(t, d):
        return rim(tile(t, d))

    old = old_rims(weak, crops, scale)
    rec["candidate_rims"] = old
    if not old or any(max(v) > 5 for v in old):
        return False
    base = []
    for rows in refs:
        if any(t not in crops or abs(crops[t][0] - t) > 1 for t, d in rows):
            return False
        values = [ring(t, d) for t, d in rows]
        if any(max(v) == 999 for v in values):
            return False
        base.append([median(v[j] for v in values) for j in (0, 1)])
    side = max((0, 1), key=lambda j: base[0][j])
    if any(v[j] < 25 or v[j] - v[1 - j] < 15 for v, j in zip(base, (side, 1 - side))):
        return False
    rec.update(
        reference_rims=base,
        reference_ids=[[d["detection_id"] for t, d in rows] for rows in refs],
    )
    evidence = []
    for t, d, peer in hits:
        if t not in crops or abs(crops[t][0] - t) > 1:
            return False
        offset = [(v - u) * scale for v, u in zip(peer["center_px"], d["center_px"])]
        if not distinct_arc(tile(t, d), side, offset) or not distinct_arc(
            tile(t, peer), 1 - side, [-v for v in offset]
        ):
            return False
        a, b = ring(t, d), ring(t, peer)
        own = a[side] - b[side]
        other = b[1 - side] - a[1 - side]
        if (
            max(*a, *b) == 999
            or a[side] < 15
            or b[1 - side] < 20
            or own < 10
            or other < 10
            or own + other < 30
        ):
            return False
        evidence.append(
            dict(
                video_ms=t,
                frame_pts_ms=crops[t][0],
                detection_id=d["detection_id"],
                mirror_id=peer["detection_id"],
                own_rim=a,
                mirror_rim=b,
                swap_margin=own + other,
            )
        )
    rec["witnesses"] = evidence
    return True


def _changes(raw, states, times, index, hits, surface, window, opp, reg, scale):
    """Keep the first old observation as a dependency of the preceding bracket.

    The independent split at that timestamp is a visual left anchor only.
    Do not emit an update or retire the old measurement there.
    """
    left, b = index[hits[0][0]], index[hits[-1][0]]
    a = left + 1
    if a > b or (
        b + 1 < len(states)
        and states[b + 1].get("position")
        and not states[b + 1].get("break_before")
    ):
        return []
    retired = {
        did for state in states[a : b + 1] for did in state.get("observation_ids", ())
    }
    keys = (
        "observation_ids",
        "support_ids",
        "identity_support_ids",
        "native_neighbor_ids",
    )
    if any(
        retired.intersection(state.get(key) or ())
        for i, state in enumerate(states)
        if not a <= i <= b
        for key in keys
    ):
        return []
    uid = states[a]["player_uid"]
    points = []
    stamps = [t for t, d, m in hits]
    for i in range(a, b + 1):
        n = bisect_left(stamps, times[i])
        if not 0 < n < len(hits):
            return []
        ta, da, ma = hits[n - 1]
        tb, db, mb = hits[n]
        weight = (times[i] - ta) / (tb - ta)
        xy = [
            v + (w - v) * weight for v, w in zip(da["center_plot"], db["center_plot"])
        ]
        support = [c["detection_id"] for c in (da, ma, db, mb)]
        if (
            not 0 < weight <= 1
            or not valid_point(xy)
            or surface.distance_at(xy) > 0.75
            or retired.intersection(support)
            or len(set(support)) != 4
        ):
            return []
        peer = opp[i]
        if (
            peer.get("method") not in ("v2_track_assignment", "v2_bracket")
            or peer.get("identity_status") != "assigned"
            or peer.get("position_source")
            not in ("observed", "tracked", "interpolated")
            or not valid_point(peer.get("position"))
        ):
            return []
        pair_gap = (
            dist(
                transform(xy, reg, inverse=True),
                transform(peer["position"], reg, inverse=True),
            )
            * scale
        )
        if not 3 <= pair_gap <= 13.5:
            return []
        p = dict(states[i])
        retire_measurements(states[i], p)
        p.update(
            position=xy,
            method=METHOD,
            identity_candidates=[uid],
            position_source="interpolated",
            support_ids=support,
            break_before=bool(i == a or states[i].get("break_before")),
            uncertainty={
                "radius_percent": max(
                    4.5, p.get("uncertainty", {}).get("radius_percent", 0)
                )
            },
            partial_portrait_pts=[ta, tb],
        )
        points.append(
            dict(video_ms=times[i], player_uid=uid, window_id=window, replacement=p)
        )
    return [] if carrier_conflict(raw, uid, points) else points


def propose_mirror_slots(
    raw, routes, *, surface, source, media=None, read=crop_reader, _timeline=None
):
    out = dict(windows=[], proposals=[], considered=0, proposed=0)
    for candidate in slot_windows(raw, routes, surface, source, _timeline):
        timeline = candidate.timeline
        fs, times, index, teams, obs, ticks, barriers = timeline
        rect = source["registration"]["rect"]
        scale = candidate.scale
        slot, uid = candidate.slot, candidate.uid
        a, b, weak = candidate.start, candidate.stop, candidate.weak
        roster = {r["player_uid"]: r["agent"].casefold() for r in routes["roster"]}
        mirrors = [
            u
            for u in teams
            if teams[u] != teams[uid]
            and roster.get(uid)
            and roster[uid] == roster.get(u)
        ]
        if len(mirrors) != 1:
            continue
        rival = mirrors[0]
        opp_slot = next(
            j for j, p in enumerate(fs[0]["players"]) if p["player_uid"] == rival
        )
        states = candidate.states
        opp = [f["players"][opp_slot] for f in fs]
        rec = dict(
            player_uid=uid,
            mirror_uid=rival,
            start_ms=times[a],
            end_ms=times[b],
            status="boundary",
        )
        window = len(out["windows"])
        out["windows"].append(rec)
        if (
            not _continuous(raw, fs, states, times, a, b, barriers, obs, ticks)
            or any(list(obs[t].get("roi_px", ())) != list(rect) for t, d in weak)
            or any(
                obs[t].get("pov_nameplate", {}).get("player_uid") == uid
                for t, d in weak
            )
        ):
            continue
        old = states[a]["position"]
        refs = _persistent(timeline, slot, opp_slot, old, rect, rec)
        if not refs:
            rec["status"] = "no_persistent_mark"
            continue
        hits = _witness_run(timeline, uid, rival, scale, old, times[a], times[b])
        if not hits:
            rec["status"] = "no_unique_split"
            continue
        if any(
            list(obs[t].get("roi_px", ())) != list(rect)
            or any(
                dist(
                    transform(v["center_px"], source["registration"]),
                    v["center_plot"],
                )
                > 0.25
                for v in (d, m)
            )
            for t, d, m in hits
        ):
            rec["status"] = "unregistered_split"
            continue
        start, end = index[hits[0][0]], index[hits[-1][0]]
        if not _continuous(
            raw, fs, opp, times, start, end, barriers, obs, ticks
        ) or any(
            opp[i].get("break_before")
            or opp[i].get("boundary_reason")
            or opp[i].get("identity_conflict")
            for i in range(start + 1, end + 1)
        ):
            continue
        rec.update(
            original_start_ms=times[a],
            original_end_ms=times[b],
            start_ms=times[start + 1],
            end_ms=times[end],
        )
        stamps = (
            {t for t, d in weak}
            | {t for rows in refs for t, d in rows}
            | {t for t, d, m in hits}
        )
        crops = read(media, stamps, rect, scale)
        if not _pixels(refs, weak, hits, crops, scale, rec):
            rec["status"] = "no_dual_colour_proof"
            continue
        proposals = _changes(
            raw,
            states,
            times,
            index,
            hits,
            surface,
            window,
            opp,
            source["registration"],
            scale,
        )
        if proposals:
            rec["status"] = "proposed"
            out["proposals"].extend(proposals)
        else:
            rec["status"] = "unsafe_join"
    out.update(
        considered=len(out["windows"]),
        proposed=sum(w["status"] == "proposed" for w in out["windows"]),
    )
    return out
