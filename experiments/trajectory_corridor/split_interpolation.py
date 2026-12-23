"""Review an implausible detour from a team stack to a mirrored opponent."""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _observed, _path
from .recovery_guards import portrait_evidence, relocated_players


def _spans(rows, times, uid, rival):
    # Several short interpolations and shared boxes can form a single excursion.
    def bracket(i):
        p = rows[i][uid]
        return (
            p.get("method") == "v2_bracket" and p.get("identity_status") == "ambiguous"
        )

    for active, indices in groupby(range(len(rows)), bracket):
        if not active:
            continue
        span = list(indices)
        a, b = span[0] - 1, span[-1] + 1
        if a < 0 or b == len(rows) or times[b] - times[a] < 1800:
            continue
        left, tip = rows[a][uid], rows[b][uid]
        other = rows[b][rival].get("position")
        if not _observed(left) or not _observed(tip) or not valid_point(other):
            continue
        site = tip["position"]
        if dist(site, other) > 4.5 or dist(left["position"], site) <= max(
            18, 2 + 0.008 * (times[b] - times[a])
        ):
            continue

        visits = []
        for i in range(b, len(rows)):
            if times[i] - times[a] > 12000:
                break
            p = rows[i][uid]
            if not p.get("observation_ids") or not valid_point(p.get("position")):
                continue
            here = p["position"]
            mirror = rows[i][rival].get("position")
            if valid_point(mirror) and dist(mirror, here) <= 4.5:
                visits.append(i)
                continue
            if len(visits) >= 3 and (
                (_observed(p) and p.get("identity_status") == "assigned")
                or p.get("method") == "v2_visible_team_group"
            ):
                last = visits[-1]
                if dist(rows[last][uid]["position"], here) > max(
                    15, 2 + 0.008 * (times[i] - times[last])
                ):
                    yield a, b, i
            break


def _portrait(evidence, row, t, uid, rival):
    p = row[uid]
    if not _observed(p) or set(p["observation_ids"]).intersection(
        row[rival].get("observation_ids", ())
    ):
        return False
    for oid in p["observation_ids"]:
        if not evidence.allows(t, oid, uid):
            continue
        d = evidence.detection(t, oid)
        scores = d.get("visual_identity_scores", {})
        if (
            d.get("visual_team_uid") == evidence.teams[uid]
            and d.get("detector_score", 0) >= 0.4
            and scores.get(uid, 0) >= max(0.6, scores.get(rival, 0) + 0.25)
            and valid_point(d.get("center_plot"))
            and dist(p["position"], d["center_plot"]) <= 1
        ):
            return True
    return False


def _shared(evidence, t, row, uid, peer):
    p = row[uid]
    return (
        p.get("method") == "v2_visible_team_group"
        and set(p.get("identity_candidates") or ()) == {uid, peer}
        and any(
            oid in row[peer].get("observation_ids", ())
            and evidence.allows(t, oid, uid)
            and evidence.allows(t, oid, peer)
            for oid in p.get("observation_ids", ())
        )
    )


def _support(rows, times, evidence, uid, rival, peer, a, b, c, start, end):
    before, after = [], []
    guide = []
    site = rows[b][uid]["position"]
    for i in range(start, end + 1):
        t, row = times[i], rows[i]
        if (
            a <= i <= c
            and _observed(row[peer])
            and any(
                evidence.allows(t, oid, peer) for oid in row[peer]["observation_ids"]
            )
        ):
            guide.append(i)
        if (
            100 <= abs(t - times[b]) <= 2600
            and _portrait(evidence, row, t, rival, uid)
            and dist(row[rival]["position"], site) <= 6
        ):
            (before if i < b else after).append(t)
    # Each side needs multiple distinct frames spanning at least 100 ms.
    if any(len(side) < 3 or side[-1] - side[0] < 100 for side in (before, after)):
        return False
    return (
        len(guide) >= 4
        and all(times[j] - times[i] <= 500 for i, j in pairwise([a, *guide, c]))
        and all(
            dist(rows[i][peer]["position"], rows[j][peer]["position"])
            <= 1.5 + 0.008 * (times[j] - times[i])
            for i, j in pairwise(guide)
        )
    )


def proposals(raw, route, source):
    """Use only a named companion and independently tracked mirror as witnesses."""
    if (
        raw.get("minimap_team_uid") is not None
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    frames = route["frames"]
    times = [f["video_ms"] for f in frames]
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    roster = {p["player_uid"]: p for p in route["roster"]}
    native = None
    evidence = None
    result = []
    for uid, person in roster.items():
        agent, team = person.get("agent"), person.get("team_uid")
        others = [
            u
            for u, p in roster.items()
            if p.get("agent") == agent and p.get("team_uid") and p["team_uid"] != team
        ]
        if not agent or not team or len(others) != 1:
            continue
        rival = others[0]
        for a, b, c in _spans(rows, times, uid, rival):
            start, end = a, c
            while start and times[a] - times[start - 1] <= 600:
                start -= 1
            while end + 1 < len(rows) and times[end + 1] - times[c] <= 400:
                end += 1
            if not valid_minimap_frame(frames[b]):
                continue
            if evidence is None:
                evidence = portrait_evidence(raw)
                native = [
                    {p["player_uid"]: p for p in f["players"]} for f in raw["frames"]
                ]
            peers = [
                v
                for v, p in roster.items()
                if v != uid
                and p.get("team_uid") == team
                and sum(
                    _shared(evidence, times[i], rows[i], uid, v)
                    for i in range(start, a)
                )
                >= 3
            ]
            if len(peers) != 1:
                continue
            peer = peers[0]
            actors = {uid, peer, rival}
            if (
                not _continuous(frames, rows, actors, start, end)
                or any(not actors.issubset(native[i]) for i in range(start, end + 1))
                or not _continuous(raw["frames"], native, actors, start, end)
                or actors & relocated_players(raw, times[start], times[end])
                or any(
                    protected_player(rows[i][v]) or protected_player(native[i][v])
                    for i in range(start, end + 1)
                    for v in actors
                )
                or any(
                    not valid_point(rows[i][peer].get("position"))
                    or dist(rows[i][peer]["position"], rows[i][uid]["position"]) > 3.5
                    for i in (a, c)
                )
            ):
                continue
            # A teleport-capable agent needs independent membership of the same
            # stack on both sides, including a portrait after the return.
            shared_exit = (
                sum(
                    _shared(evidence, times[i], rows[i], uid, peer)
                    for i in range(c, end + 1)
                )
                >= 3
            )
            if (
                teleport_agent(agent)
                and not shared_exit
                or not any(
                    _portrait(evidence, rows[i], times[i], uid, rival)
                    for i in range(start, a + 1)
                )
                or not any(
                    _portrait(evidence, rows[i], times[i], uid, rival)
                    for i in range(c, end + 1)
                )
                or not _support(
                    rows, times, evidence, uid, rival, peer, a, b, c, start, end
                )
            ):
                continue
            points = _path(frames, rows, uid, peer, [peer], a, (a + c) // 2, c)
            if points:
                result.append(
                    dict(
                        player_uid=uid,
                        guide=peer,
                        mirror=rival,
                        start_ms=times[a],
                        end_ms=times[c],
                        reason="mirrored_stack_detour",
                        points=points,
                    )
                )
    return result
