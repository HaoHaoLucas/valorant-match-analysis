"""Resolve observer colors within a live round using independent visual witnesses."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby

from .agent_names import agent_key


def portrait_witnesses(observations, roster):
    agents = defaultdict(list)
    for p in roster:
        agents[agent_key(p["agent"])].append(p)
    votes = []
    for obs in observations:
        for d in obs["detections"]:
            v = d.get("_color_input")
            if not v or not v["eligible"]:
                continue
            agent, score = max(v["portrait"].items(), key=lambda item: item[1])
            players = agents[agent_key(agent)]
            color = v["label"]
            if (
                len(players) == 1
                and color in ("red", "teal")
                and v["isolated"]
                and score >= 0.98
                and d["detector_score"] >= 0.75
                and v["colors"][color] >= 0.98
            ):
                votes.append(
                    (
                        obs["video_ms"],
                        players[0]["player_uid"],
                        color,
                        d["detection_id"],
                    )
                )
    return votes


def feed_witnesses(feed):
    votes = []
    for event in (feed or {}).get("events", []):
        readings = event.get("readings", [])
        colors = {r.get("color") for r in readings}
        if (
            event.get("victim_status_badge")
            or len(colors) != 1
            or not colors <= {"red", "teal"}
            or len({r["video_ms"] for r in readings}) < 2
            or any(r.get("player_uid") != event["player_uid"] for r in readings)
        ):
            continue
        first = readings[0]["video_ms"]
        votes.append(
            (
                first,
                event["player_uid"],
                colors.pop(),
                f"killfeed:{first}:{event['player_uid']}",
            )
        )
    return votes


_CONFLICT = object()


def consensus(votes, teams, roster, method):
    """Each named player has one vote. Suppress a player with mixed or fleeting evidence."""
    by_player = defaultdict(lambda: defaultdict(dict))
    for t, uid, color, ident in votes:
        if uid in roster and color in ("red", "teal"):
            by_player[uid][color].setdefault(int(t // 500), (t, ident))
    orientations = defaultdict(list)
    for uid, sides in by_player.items():
        ordered = sorted(sides.items(), key=lambda row: len(row[1]), reverse=True)
        color, bins = ordered[0]
        if method == "named_killfeed":
            if len(ordered) != 1:
                return _CONFLICT
        else:
            if len(bins) < 2 or (
                max(v[0] for v in bins.values()) - min(v[0] for v in bins.values())
                < 450
            ):
                continue
            if len(bins) < 0.95 * sum(len(x) for x in sides.values()):
                continue
        red = (
            roster[uid]
            if color == "red"
            else next(t for t in teams if t != roster[uid])
        )
        orientations[red].append(
            dict(
                uid=uid,
                color=color,
                bins=len(bins),
                evidence_id=next(iter(bins.values()))[1],
            )
        )
    if len(orientations) > 1:
        return _CONFLICT
    if not orientations:
        return None
    red, witnesses = next(iter(orientations.items()))
    if len(witnesses) < 2 or (
        method == "sidebar_ocr" and len({w["color"] for w in witnesses}) != 2
    ):
        return None
    return red, witnesses


def complete_mapping(report, observations, frames, roster, feed, sidebar):
    """Leave named HUD intervals intact. Never propagate through a replay or HUD conflict."""
    intervals = report["intervals"]
    uid_team = {p["player_uid"]: p["team_uid"] for p in roster}
    teams = set(uid_team.values())
    if len(teams) != 2:
        return
    barriers = sorted(
        [f["video_ms"] for f in frames if f.get("validity", {}).get("broadcast_replay")]
        + [i["start_ms"] for i in intervals if i["status"] == "conflicting_named_hud"]
    )
    pts = [o["video_ms"] for o in observations]
    feed_votes = None if callable(feed) else feed_witnesses(feed)
    for _, block in groupby(intervals, lambda i: bisect_right(barriers, i["start_ms"])):
        block = [i for i in block if i["status"] != "conflicting_named_hud"]
        pending = [i for i in block if i["status"] == "insufficient_paired_named_hud"]
        if not pending:
            continue
        low, high = block[0]["start_ms"], block[-1]["end_ms"]
        segment = observations[bisect_left(pts, low) : bisect_right(pts, high)]
        votes = portrait_witnesses(segment, roster)
        valid_times = [
            f["video_ms"]
            for f in frames
            if low <= f["video_ms"] <= high
            and f.get("view_valid")
            and not f.get("validity", {}).get("cut")
            and not f.get("validity", {}).get("broadcast_replay")
        ]
        first = consensus(votes, teams, uid_team, "unique_portraits")
        valid_set = set(valid_times)
        if first is _CONFLICT:
            continue
        if not first and feed_votes is None:
            feed_votes = feed_witnesses(feed())
        second = consensus(
            [v for v in (feed_votes or ()) if v[0] in valid_set],
            teams,
            uid_team,
            "named_killfeed",
        )
        if second is _CONFLICT:
            continue
        if first and second and first[0] != second[0]:
            continue
        if first:
            method, result = "unique_portraits", first
        elif second:
            method, result = "named_killfeed", second
        else:
            method = "sidebar_ocr"
            result = (
                consensus(sidebar(valid_times), teams, uid_team, method)
                if sidebar and valid_times
                else None
            )
        if not result or result is _CONFLICT:
            continue
        red, witnesses = result
        pair = {"red": red, "teal": next(t for t in teams if t != red)}
        if any(
            set(i.get("claims", {}).get(c, [])) - {team}
            or i.get("mapping", {}).get(c, {}).get("team_uid", team) != team
            for i in block
            for c, team in pair.items()
        ):
            continue
        for i in pending:
            i.update(
                status="visual_consensus",
                method=method,
                witnesses=witnesses,
                mapping={
                    c: dict(
                        team_uid=team,
                        method=method,
                        evidence_ids=[v["evidence_id"] for v in witnesses],
                    )
                    for c, team in pair.items()
                },
            )
