"""Offline review of mirrored brackets using the original detector observations."""

from math import dist
from src.vod_enrichment.alignment import valid_minimap_frame, nonlive_frame
from src.vod_enrichment.trajectory_team_paths import valid_point
from .mirrored_brackets import proposals
from .physical_paths import physical_proposals


def _supports(detection, uid, other, team):
    scores = detection.get("visual_identity_scores", {})
    return scores.get(uid, 0) >= max(
        0.65, scores.get(other, 0) + 0.25
    ) and detection.get("visual_team_uid") in (None, team)


def _evidence(plan, observations, frames, teams):
    uid, rival = plan["player_uid"], plan["mirror"]
    tip, end = plan["contested_ms"], plan["end_ms"]

    def player(t, u):
        return next(p for p in frames[t]["players"] if p["player_uid"] == u)

    if any(
        player(t, u).get("verified_displacement")
        for t in frames
        if plan["start_ms"] <= t <= end
        for u in (uid, rival, plan["guide"])
    ):
        return
    site = player(tip, uid)["position"]
    returned = player(end, uid)["position"]
    sides = [set(), set()]
    colors, target_colors, returns = set(), set(), set()
    side_ticks = [set(), set()]
    return_ticks = set()
    found_tip = False
    for obs in observations:
        t = obs["video_ms"]
        dt = t - tip
        if abs(dt) > 700 and not 0 <= t - end <= 500:
            continue
        f = frames[t]
        if (
            obs.get("cut")
            or f.get("cut")
            or nonlive_frame(f)
            or f.get("validity", {}).get("cut")
        ):
            return
        if not obs.get("view_valid") or not valid_minimap_frame(f):
            continue
        own, opp = player(t, uid), player(t, rival)
        own_ids = set(own.get("observation_ids", ()))
        opp_ids = set(opp.get("observation_ids", ()))
        local_own, local_opp = set(), set()
        for d in obs["detections"]:
            key = d["detection_id"]
            pos = d.get("center_plot")
            if d.get("detector_score", 0) < 0.6 or not valid_point(pos):
                continue
            color = d.get("visual_team_uid")
            target = _supports(d, uid, rival, teams[uid])
            if (
                0 <= t - end <= 500
                and key in own_ids - opp_ids
                and target
                and color == teams[uid]
                and own.get("identity_status") == "assigned"
                and own.get("life_state") == "alive"
                and dist(pos, returned) <= 4
            ):
                returns.add(key)
                return_ticks.add(t)
            if abs(dt) > 700 or dist(site, pos) > 3:
                continue
            if t == tip and key in own_ids:
                found_tip = True
            if target:
                local_own.add(key)
                if color == teams[uid]:
                    target_colors.add(t)
            if _supports(d, rival, uid, teams[rival]):
                local_opp.add(key)
                if (
                    abs(dt) >= 150
                    and key in opp_ids - own_ids
                    and opp.get("identity_status") == "assigned"
                ):
                    sides[int(dt > 0)].add(key)
                    side_ticks[int(dt > 0)].add(t)
                    if color == teams[rival]:
                        colors.add(t)
        # Two distinct portraits at the same site can be a genuine crossing.
        if local_own and local_opp:
            return
    if (
        found_tip
        and min(map(len, sides + side_ticks)) >= 3
        and sides[0].isdisjoint(sides[1])
        and colors
        and len(target_colors) < 3
        and min(len(returns), len(return_ticks)) >= 3
    ):
        return dict(
            rival_before=len(side_ticks[0]),
            rival_after=len(side_ticks[1]),
            rival_color=len(colors),
            target_color=len(target_colors),
            return_color=len(return_ticks),
        )


def evaluate(raw, route, source, *, physical=False):
    """Filter review candidates only. Match detector ticks to exact native PTS."""
    result = proposals(route, source)
    if not result:
        return []
    meta = raw.get("provenance", {})
    if (
        any(
            not raw.get(k) or raw[k] != route.get(k)
            for k in ("roster", "map_uid", "asset_id")
        )
        or not source.get("media_sha256")
        or meta.get("media_sha256") != source["media_sha256"]
        or meta.get("matched_replay_positions_used") is not False
    ):
        raise ValueError("Unbound detector input")
    frames = {f["video_ms"]: f for f in route["frames"]}
    teams = {p["player_uid"]: p["team_uid"] for p in route["roster"]}
    obs = raw["observations"]
    seen = set()
    for row in obs:
        t = row["video_ms"]
        if t not in frames or frames[t]["round_uid"] != row["round_uid"] or t in seen:
            raise ValueError("Detector round or timeline mismatch")
        seen.add(t)
    accepted = [
        dict(p, identity_evidence=e)
        for p in result
        if (e := _evidence(p, obs, frames, teams))
    ]
    return physical_proposals(route, source, accepted) if physical else accepted
