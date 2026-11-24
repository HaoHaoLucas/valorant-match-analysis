"""Locate an obscured player when the roster and a short native portrait sequence agree."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby
import math

from .agent_names import agent_key
from . import trajectory_route_appearance as visual
from .trajectory_route_camera_portraits import CameraPortraits
from .trajectory_route_occluded_portrait import _consistent_runs
from .trajectory_route_overlap import _apply as connect_knots
from .trajectory_route_visible_gaps import _spans
from .trajectory_routes import SPEED, _estimate


@dataclass
class Contact:
    index: int
    candidate: dict
    player: dict
    companion: dict
    hue: str
    other_observations: list


def _prior(state):
    return (
        state.get("position") is not None
        and state.get("position_source") == "prior_only"
        and state.get("identity_status") == "ambiguous"
        and not state.get("observation_ids")
        and state.get("method") != "roster_supported_crowd"
        and not state.get("break_before")
        and not state.get("verified_displacement")
        and not (state.get("provenance") or {}).get("human_confirmed")
    )


def _seed(index, rows, frame, roster, player, hue, diameter):
    """All other living teammates must own distinct, visually identified detections."""
    team = player["team_uid"]
    visible = {row["id"]: row for row in rows if row.get("color") == hue and row["color_score"] >= 0.90}
    accounted = {}
    for state in frame["players"]:
        uid = state["player_uid"]
        if (
            uid == player["player_uid"]
            or roster[uid]["team_uid"] != team
            or state["life_state"] == "dead"
        ):
            continue
        ids = visible.keys() & set(state.get("observation_ids") or [])
        if not visual.named_root(state) or len(ids) != 1:
            return
        key = ids.pop()
        row = visible[key]
        if key in accounted or agent_key(row["agent"]) != agent_key(roster[uid].get("agent")) or row["score"] < 0.90:
            return
        accounted[key] = uid
    remaining = visible.keys() - accounted.keys()
    if len(accounted) < 2 or len(remaining) != 1:
        return
    row = visible[remaining.pop()]
    if agent_key(row["agent"]) != agent_key(player["agent"]) or row["score"] < 0.55 or row["margin"] < 0.20:
        return
    if any(row["id"] in (p.get("observation_ids") or []) for p in frame["players"]):
        return
    neighbors = [
        key for key in accounted if math.dist(row["center"], visible[key]["center"]) <= 0.85 * diameter
    ]
    if (
        len(neighbors) == 1
        and math.dist(row["center"], visible[neighbors[0]]["center"]) >= 0.25 * diameter
    ):
        return Contact(index, row, player, roster[accounted[neighbors[0]]], hue, sorted(accounted))


def _confirmation(rows, seed, agent, companion, hue, diameter):
    candidates = [
        r
        for r in rows
        if r.get("color") == hue and r["color_score"] >= 0.95 and r.get("detection", 0) >= 0.5
    ]
    targets = [r for r in candidates if agent_key(r["agent"]) == agent_key(agent) and r["score"] >= 0.94]
    if len(targets) != 1 or math.dist(targets[0]["center"], seed["center"]) > 0.5 * diameter:
        return
    target = targets[0]
    if any(
        agent_key(r["agent"]) == agent_key(companion)
        and r["score"] >= 0.9
        and 0.25 * diameter <= math.dist(r["center"], target["center"]) <= diameter
        for r in candidates
    ):
        return dict(
            center_px=target["center"], agent_score=target["score"], detector_score=target["detection"]
        )


def _pair(rows, frame, companion, agent, hue, diameter):
    """Two nearby centers persist, and neither belongs to another named player."""
    owners = {
        key: p["player_uid"]
        for p in frame["players"]
        if visual.named_root(p)
        for key in p["observation_ids"]
    }
    choices = [
        r
        for r in rows
        if r.get("color") == hue
        and r["color_score"] >= 0.9
        and owners.get(r["id"]) in (None, companion["player_uid"])
    ]
    pairs = {}
    for lead in choices:
        if agent_key(lead["agent"]) != agent_key(companion["agent"]) or lead["score"] < 0.8:
            continue
        for other in choices:
            if agent_key(other["agent"]) not in (agent_key(companion["agent"]), agent_key(agent)) and other["score"] > 0.9:
                continue
            if 0.25 * diameter <= math.dist(lead["center"], other["center"]) <= diameter:
                keys = tuple(sorted((lead["id"], other["id"])))
                pairs[keys] = [(a + b) / 2 for a, b in zip(lead["position"], other["position"])]
    if len(pairs) == 1:
        ids, xy = next(iter(pairs.items()))
        return dict(position=xy, ids=ids)


def _confirm(source, model, times, interval, contact):
    selected = []
    origin = times[contact.index]
    for t in times[
        max(interval.start, bisect_left(times, origin - 180)) : min(
            interval.stop, bisect_right(times, origin + 180)
        )
    ]:
        if not selected or t - selected[-1] >= 30:
            selected.append(t)
    run = []
    diameter = source["avatar_diameter_px"]
    reg = source["registration"]
    for t, roi in visual._crops_at(source["media_path"], reg["rect"], selected):
        row = _confirmation(
            model.read(roi, diameter),
            contact.candidate,
            contact.player["agent"],
            contact.companion["agent"],
            contact.hue,
            diameter,
        )
        if row is None:
            run.clear()
            continue
        if run and t - run[-1]["video_ms"] > 75:
            run.clear()
        run.append(dict(video_ms=t, **row))
        if len(run) >= 3 and t - run[0]["video_ms"] >= 80:
            return run


def _place(frames, seq, times, sampled, interval, contact, burst, source, surface):
    """Join only a continuously visible two-icon run containing the confirmed sample."""
    anchor = contact.index
    diameter = source["avatar_diameter_px"]
    plot_diameter = 100 * diameter / max(source["registration"]["rect"][2:])
    readings = {}
    for i in interval:
        if i in sampled and abs(times[i] - times[anchor]) <= 3000:
            pair = _pair(
                sampled[i], frames[i], contact.companion, contact.player["agent"], contact.hue, diameter
            )
            if pair:
                readings[i] = pair
    run = next((ks for ks in _consistent_runs(times, readings) if anchor in ks), [])
    if len(run) < 4 or times[run[-1]] - times[run[0]] < 600:
        return False
    if sum(math.dist(seq[i]["position"], readings[i]["position"]) > plot_diameter for i in run) < 3:
        return False
    if (
        max(math.dist(readings[run[0]]["position"], readings[i]["position"]) for i in run)
        < 0.35 * plot_diameter
    ):
        return False
    left = max(interval.start, bisect_left(times, times[run[0]] - 450))
    right = min(interval.stop - 1, bisect_left(times, times[run[-1]] + 450))
    peer = [
        next(p for p in f["players"] if p["player_uid"] == contact.companion["player_uid"])
        for f in frames[left : right + 1]
    ]
    if (
        any(p.get("life_state") == "dead" or p.get("camera_gap_estimate") for p in peer)
        or any(p.get("verified_displacement") or p.get("break_before") for p in peer[1:])
        or len({p["life_segment_id"] for p in peer if p.get("life_segment_id")}) > 1
    ):
        return False
    knots = {i: (readings[i]["position"], list(readings[i]["ids"])) for i in run}
    updates = connect_knots(times, seq, knots, left, right, SPEED, surface)
    if not any(i == anchor and math.dist(xy, readings[i]["position"]) < 1.0e-6 for i, xy, _ in updates):
        return False
    support = [
        dict(
            video_ms=times[anchor],
            source="roster_supported_crowd",
            player_uid=contact.player["player_uid"],
            companion_uid=contact.companion["player_uid"],
            candidate_id=contact.candidate["id"],
            candidate_score=contact.candidate["score"],
            roster_observation_ids=contact.other_observations,
            native_confirmations=burst,
        )
    ]
    for i, xy, ids in updates:
        if ids:
            _estimate(
                seq[i],
                xy,
                "prior_only",
                "roster_supported_crowd",
                plot_diameter + SPEED * abs(times[anchor] - times[i]),
                support,
            )
            seq[i]["identity_candidates"] = sorted((contact.player["player_uid"], contact.companion["player_uid"]))
            seq[i]["group_evidence_ids"] = list(dict.fromkeys(ids))
    return True


def apply(routes, source, centers, classifications, manifest, surface=None):
    if not classifications or not manifest or not centers.get("team_colors"):
        return
    frames = routes["frames"]
    times = [f["video_ms"] for f in frames]
    sampled = {i: classifications[t] for i, t in enumerate(times) if t in classifications}
    roster = {p["player_uid"]: p for p in routes["roster"]}
    palette = {team: hue for hue, team in centers["team_colors"].items()}
    diameter = source["avatar_diameter_px"]
    if len(palette) != 2 or len(centers["team_colors"]) != 2:
        return
    allowed = [visual.valid(f) for f in frames]
    model = None
    for uid, player in roster.items():
        hue = palette.get(player["team_uid"])
        if (
            not hue
            or not player.get("agent")
            or sum(
                (p["team_uid"], p.get("agent")) == (player["team_uid"], player["agent"])
                for p in roster.values()
            )
            != 1
        ):
            continue
        seq = [next(p for p in f["players"] if p["player_uid"] == uid) for f in frames]
        for start, stop in _spans(frames, seq, times, allowed):
            if any(visual.named_root(p) for p in seq[start:stop]):
                continue

            for eligible, group in groupby(range(start, stop), lambda i: _prior(seq[i])):
                if not eligible:
                    continue
                positions = list(group)
                interval = range(positions[0], positions[-1] + 1)
                contacts = []
                for i in interval:
                    if i in sampled:
                        contact = _seed(i, sampled[i], frames[i], roster, player, hue, diameter)
                        if contact:
                            contacts.append(contact)
                if not contacts or len({c.companion["player_uid"] for c in contacts}) != 1:
                    continue
                for contact in sorted(contacts, key=lambda c: -c.candidate["score"]):
                    if model is None:
                        model = CameraPortraits(manifest)
                    burst = _confirm(source, model, times, interval, contact)
                    if burst and _place(
                        frames, seq, times, sampled, interval, contact, burst, source, surface
                    ):
                        break
