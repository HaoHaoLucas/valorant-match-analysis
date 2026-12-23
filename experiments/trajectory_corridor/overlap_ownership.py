"""Offline proposals for impossible detours while a teammate covers a portrait.

A companion's position is never identity evidence by itself. Only original
detections, live frames and current route assignments are consulted. No
proposal promotes an estimated position to a new observation.
"""

from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_teleport import teleport_agent

from .mirrored_brackets import _continuous, _guide, _observed, _path
from .recovery_guards import portrait_evidence, relocated_players


def _strong(evidence, tick, d, uid, team):
    return (
        valid_point(d.get("center_plot"))
        and d.get("visual_team_uid") == team
        and evidence.allows(tick["video_ms"], d["detection_id"], uid)
        and d.get("detector_score", 0) >= 0.55
        and d.get("visual_identity_scores", {}).get(uid, 0) >= 0.85
    )


def _matches(p, d):
    return (
        _observed(p)
        and d.get("detection_id")
        and p["observation_ids"] == [d["detection_id"]]
        and valid_point(d.get("center_plot"))
        and dist(d["center_plot"], p["position"]) < 1
    )


def _confirmed(evidence, row, tick, uid, team):
    p = row[uid]
    if not _observed(p):
        return False
    did = p["observation_ids"][0]
    return any(
        d.get("detection_id") == did
        and _matches(p, d)
        and _strong(evidence, tick, d, uid, team)
        for d in tick["detections"]
    )


def _contacts(evidence, frames, rows, ticks, times, uid, team):
    """Admit a named shared contact when a portrait starts hidden."""
    anchors = {
        i
        for i, t in ticks.items()
        if rows[i][uid].get("identity_status") == "assigned"
        and _confirmed(evidence, rows[i], t, uid, team)
    }
    left = peer = None
    shared = None
    for i, row in enumerate(rows):
        if not valid_minimap_frame(frames[i]) or row[uid].get("life_state") not in (
            "alive",
            "unknown",
        ):
            shared = None
            continue
        if i in anchors:
            if left is not None and 1000 <= times[i] - times[left] <= 15000:
                yield left, i, peer
            left, peer = i, None
            shared = None
            continue
        p = row[uid]
        if p.get("method") != "v2_visible_team_group":
            shared = None
            continue
        if i not in ticks:
            continue
        # A companion needs to own the same portrait on multiple ticks.
        candidates = set(p.get("identity_candidates", []))
        if uid not in candidates or len(candidates) != 2:
            shared = None
            continue
        other = next(iter(candidates - {uid}))
        if (
            other not in row
            or not _confirmed(evidence, row, ticks[i], other, team)
            or not set(p.get("observation_ids", ())).intersection(
                row[other]["observation_ids"]
            )
        ):
            continue
        if not shared or shared[2] != other or times[i] - times[shared[1]] > 250:
            shared = i, i, other, 1
        else:
            shared = shared[0], i, other, shared[3] + 1
        if shared[3] >= 4 and times[i] - times[shared[0]] >= 500:
            left, peer = i, other


def _collision(evidence, rows, ticks, times, uid, opponents, far):
    """A single shared box is insufficient. Confirm the passing rival on both sides."""
    for i in far:
        p = rows[i][uid]
        if not _observed(p) or p.get("identity_status") != "ambiguous":
            continue
        for rival, team in opponents.items():
            q = rows[i][rival]
            if (
                not _observed(q)
                or q["observation_ids"] != p["observation_ids"]
                or dist(p["position"], q["position"]) > 1
            ):
                continue
            sides = [0, 0]
            for j in ticks:
                dt = times[j] - times[i]
                if (
                    150 <= abs(dt) <= 800
                    and _confirmed(evidence, rows[j], ticks[j], rival, team)
                    and dist(rows[j][rival]["position"], p["position"]) < 5
                ):
                    sides[int(dt > 0)] += 1
            if min(sides) >= 3:
                return True
    return False


def _evidence(evidence, rows, ticks, times, uid, team, guide, opponents, a, c, shared):
    # Require a remote assignment unreachable from at least one endpoint.
    # This is only a trigger, never sufficient to reject a real displacement.
    far = []
    side_votes = set()
    last_guide = a
    for i, tick in ticks.items():
        pos = rows[i][guide]["position"]
        p = rows[i][uid]
        if not valid_point(pos):
            return
        if _confirmed(evidence, rows[i], tick, guide, team):
            if times[i] - times[last_guide] > 2000:
                return
            last_guide = i
        if (
            _observed(p)
            and dist(p["position"], pos) > 15
            and any(
                dist(rows[j][uid]["position"], p["position"])
                > 2 + 0.008 * abs(times[j] - times[i])
                for j in (a, c)
            )
        ):
            if not any(_matches(p, d) for d in tick["detections"]):
                return
            far.append(i)
        strong = [
            d for d in tick["detections"] if _strong(evidence, tick, d, uid, team)
        ]
        if any(dist(d["center_plot"], pos) > 4.5 for d in strong):
            return
        if last_guide == i and min(times[i] - times[a], times[c] - times[i]) >= 500:
            for d in strong:
                if (
                    d.get("detection_id")
                    and d["detection_id"] not in rows[i][guide]["observation_ids"]
                    and dist(d["center_plot"], pos) >= 1
                ):
                    side_votes.add(d["detection_id"])
                    break
    if not far or last_guide == a or times[c] - times[last_guide] > 2000:
        return
    if shared:
        # Group-only entry needs a brief, ambiguous island, not real tracking.
        if (
            times[far[-1]] - times[far[0]] <= 300
            and len(far) >= 2
            and all(rows[i][uid].get("identity_status") == "ambiguous" for i in far)
        ):
            return "shared_portrait_outlier"
    elif len(side_votes) >= 3:
        return "companion_portrait_return"
    elif _collision(evidence, rows, ticks, times, uid, opponents, far):
        return "companion_mirror_collision"


def proposals(raw, route, source):
    """Return estimates only, preserving the original assignments and life evidence."""
    if (
        raw["map_uid"] != route["map_uid"]
        or source["map_id"] != route["map_uid"]
        or raw["roster"] != route["roster"]
        or raw["provenance"] != route["provenance"]["upstream"]
        or raw["provenance"].get("matched_replay_positions_used") is not False
        or not source.get("media_sha256")
        or source["media_sha256"] != raw["provenance"].get("media_sha256")
    ):
        raise ValueError("Mismatched capture")
    frames = route["frames"]
    if (
        not frames
        or not source.get("map_name")
        or source["map_name"].casefold() == "bind"
    ):
        return []
    roster = {p["player_uid"]: p for p in route["roster"]}
    times = [_finite(f["video_ms"]) for f in frames]
    grid = {t: i for i, t in enumerate(times)}
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    rid = frames[0]["round_uid"]
    if (
        len(roster) != len(route["roster"])
        or len(raw["frames"]) != len(frames)
        or any(y <= x for x, y in pairwise(times))
        or any(
            f["round_uid"] != rid
            or r["round_uid"] != rid
            or r["video_ms"] != f["video_ms"]
            or row.keys() != roster.keys()
            or len(f["players"]) != len(row)
            for r, f, row in zip(raw["frames"], frames, rows)
        )
    ):
        raise ValueError("Inconsistent route grid")
    ticks = {}
    previous = -1
    for tick in raw["observations"]:
        i = grid.get(_finite(tick["video_ms"]), -1)
        if i <= previous or tick["round_uid"] != rid:
            raise ValueError("Inconsistent detection grid")
        previous = i
        if valid_minimap_frame(tick) and valid_minimap_frame(frames[i]):
            ticks[i] = tick
    evidence = portrait_evidence(raw)
    result = []
    for uid, p in roster.items():
        team = p.get("team_uid")
        if not team or not p.get("agent"):
            continue
        allies = [
            u for u, q in roster.items() if q.get("team_uid") == team and u != uid
        ]
        rivals = {
            u: q["team_uid"]
            for u, q in roster.items()
            if q.get("team_uid")
            and q["team_uid"] != team
            and p["agent"] == q.get("agent")
        }
        for a, c, shared in _contacts(evidence, frames, rows, ticks, times, uid, team):
            if (
                not _continuous(frames, rows, [uid], a, c)
                or not valid_point(rows[a][uid].get("position"))
                or (shared and (shared not in allies or teleport_agent(p["agent"])))
            ):
                continue
            guides = [u for u in allies if _guide(frames, rows, uid, u, a, c)]
            if len(guides) != 1 or shared and guides[0] != shared:
                continue
            guide = guides[0]
            if {uid, guide} & relocated_players(raw, times[a], times[c]):
                continue
            reason = _evidence(
                evidence,
                rows,
                {i: ticks[i] for i in range(a + 1, c) if i in ticks},
                times,
                uid,
                team,
                guide,
                rivals,
                a,
                c,
                shared,
            )
            if reason:
                points = _path(frames, rows, uid, guide, [guide], a, (a + c) // 2, c)
                if points:
                    result.append(
                        dict(
                            player_uid=uid,
                            start_ms=times[a],
                            end_ms=times[c],
                            reason=reason,
                            guide=guide,
                            points=points,
                        )
                    )
    return result
