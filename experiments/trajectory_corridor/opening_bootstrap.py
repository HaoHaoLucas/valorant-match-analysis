"""Estimate a missing opening prefix from a uniquely supported separation.

A companion supplies only spatial context. Require a subsequent independent
portrait for the target. Preserve every existing position and observation.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed
from .recovery_guards import portrait_evidence, relocated_players
from .weak_observation import _grid


def _vote(evidence, t, player, uid, threshold):
    if not _observed(player) or len(player["observation_ids"]) != 1:
        return False
    did = player["observation_ids"][0]
    if not evidence.allows(t, did, uid):
        return False
    d = evidence.detection(t, did)
    return (
        d.get("visual_team_uid") == evidence.teams[uid]
        and valid_point(d.get("center_plot"))
        and dist(d["center_plot"], player["position"]) <= 1
        and 0.45 <= d.get("detector_score", 0) <= 1
        and threshold <= d.get("visual_identity_scores", {}).get(uid, 0) <= 1
    )


def _confirmation(rows, times, evidence, uid, b):
    anchor = rows[b][uid]["position"]
    first = None
    for i in range(b, len(rows)):
        if times[i] - times[b] > 4000:
            break
        p = rows[i][uid]
        if not valid_point(p["position"]) or dist(p["position"], anchor) > 4.5:
            break
        if (
            p.get("identity_status") == "assigned"
            and _vote(evidence, times[i], p, uid, 0.6)
            and not any(
                p["observation_ids"][0] in other.get("observation_ids", ())
                for q, other in rows[i].items()
                if q != uid
            )
        ):
            if first is not None and times[i] - times[first] <= 500:
                return i
            first = i
    return None


def _guide(rows, times, evidence, valid, uid, b, peer):
    contact = rows[b][uid]
    if contact.get("method") == "v2_visible_team_group":
        ids = contact.get("observation_ids", ())
        if (
            set(contact.get("identity_candidates", ())) != {uid, peer}
            or len(ids) != 1
            or ids != rows[b][peer].get("observation_ids")
            or not all(evidence.allows(times[b], ids[0], q) for q in (uid, peer))
        ):
            return False
    path = [rows[i][peer]["position"] for i in valid]
    if (
        not all(valid_point(x) for x in path)
        or dist(path[-1], contact["position"]) > 3.25
        or any(dist(p, q) > 1.5 for p, q in pairwise(path))
    ):
        return False
    # Require measurements throughout the prefix. A route prolonged by
    # repeated last-known positions cannot by itself support another player.
    observations = [
        times[i] for i in valid if _vote(evidence, times[i], rows[i][peer], peer, 0.2)
    ]
    # Allow a longer gap between confirmations if the entire track
    # stays within one portrait of the first visible position.
    compact = all(dist(x, contact["position"]) <= 2 for x in path)
    return len(observations) >= max(4, len(valid) * 0.2) and max(
        y - x for x, y in pairwise([times[0], *observations, times[b]])
    ) <= (1500 if compact else 850)


def _conflict(ticks, times, rows, evidence, uid, peer, b, c):
    for tick in ticks:
        t = tick["video_ms"]
        if t > times[c]:
            break
        if (
            nonlive_frame(tick)
            or tick.get("cut")
            or tick.get("validity", {}).get("cut")
        ):
            return True
        if t >= times[b] or not valid_minimap_frame(tick):
            continue
        xy = rows[t][peer]["position"]
        for d in tick["detections"]:
            if (
                d.get("visual_identity_scores", {}).get(uid, 0) >= 0.45
                and evidence.allows(t, d["detection_id"], uid)
                and valid_point(d.get("center_plot"))
                and (not valid_point(xy) or dist(xy, d["center_plot"]) > 4)
            ):
                return True
    return False


def proposals(raw, route, source):
    """Use only a leading empty interval, never an interior gap or a prior."""
    if (
        not route["frames"]
        or raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster, rows, times, ticks, _ = _grid(raw, route, source)
    frames = route["frames"]
    evidence = portrait_evidence(raw)
    indexed = dict(zip(times, rows))
    native = [{p["player_uid"]: p for p in f["players"]} for f in raw["frames"]]
    if any(
        row.keys() != roster.keys() or len(row) != len(f["players"])
        for row, f in zip(native, raw["frames"])
    ):
        raise ValueError("Inconsistent native roster")
    windows = []
    for uid, person in roster.items():
        team = person.get("team_uid")
        if not team or not person.get("agent") or teleport_agent(person["agent"]):
            continue
        b = next(
            (i for i, r in enumerate(rows) if r[uid]["position"] is not None), None
        )
        if (
            not b
            or not 500 <= times[b] - times[0] <= 6000
            or not valid_point(rows[b][uid]["position"])
            or not valid_minimap_frame(frames[b])
        ):
            continue
        c = _confirmation(rows, times, evidence, uid, b)
        if c is None or not _continuous(frames, rows, [uid], 0, c):
            continue
        if (
            not _continuous(raw["frames"], native, [uid], 0, c)
            or any(native[i][uid].get("position") is not None for i in range(b))
            or any(
                valid_minimap_frame(frames[i]) != valid_minimap_frame(raw["frames"][i])
                for i in range(c + 1)
            )
        ):
            continue
        valid = [i for i in range(b) if valid_minimap_frame(frames[i])]
        if len(valid) < 6 or times[b] - times[valid[-1]] > 120:
            continue
        guides = [
            peer
            for peer, r in roster.items()
            if peer != uid
            and r.get("team_uid") == team
            and _guide(rows, times, evidence, valid, uid, b, peer)
        ]
        if len(guides) != 1:
            continue
        peer = guides[0]
        if (
            {uid, peer} & relocated_players(raw, times[0], times[c])
            or not _continuous(frames, rows, [peer], 0, b)
            or not _continuous(raw["frames"], native, [peer], 0, b)
            or any(
                protected_player(rows[i][q]) or protected_player(native[i][q])
                for q, end in ((uid, c), (peer, b))
                for i in range(end + 1)
            )
            or _conflict(ticks, times, indexed, evidence, uid, peer, b, c)
        ):
            continue
        points = [
            dict(video_ms=times[i], position=list(rows[i][peer]["position"]))
            for i in valid
        ]
        windows.append(
            dict(
                player_uid=uid,
                guide=peer,
                start_ms=points[0]["video_ms"],
                end_ms=points[-1]["video_ms"],
                reason="opening_separation",
                points=points,
            )
        )
    return windows
