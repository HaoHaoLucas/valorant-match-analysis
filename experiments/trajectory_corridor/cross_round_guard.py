"""Identify unreviewed V2 interpolation cells that use a later round's spawn."""

from bisect import bisect_left
from itertools import pairwise

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_clock import _finite
from src.vod_enrichment.trajectory_team_paths import observer_timeline

from .end_reset import _supported_span, crossings, reset_boundary
from .recovery_guards import (
    exclusive_guide,
    native_window,
    portrait_evidence,
    relocated_players,
    replay_overlap,
)


def _checked_claims(raw, route, previous, timeline):
    frames, times, index, teams, obs, _, _ = timeline
    uid = frames[0]["round_uid"]
    media = raw["provenance"].get("media_sha256")
    mid = route["map_uid"]
    if (
        not isinstance(previous, dict)
        or not uid
        or not mid
        or not media
        or route["provenance"].get("upstream") != raw["provenance"]
        or route["provenance"].get("matched_replay_positions_used")
        or raw["provenance"].get("matched_replay_positions_used")
        or any(t.get("minimap_team_uid") is not None for t in (raw, route))
        or len(teams) != len(route["roster"])
        or previous.get("round_uid", uid) != uid
        or previous.get("media_sha256", media) != media
        or previous.get("map_uid", mid) != mid
    ):
        raise ValueError("Expected one full observer capture and its own review")
    prefix, marker, number = uid.rpartition("-r")
    if marker and (
        prefix != mid
        or not number.isdigit()
        or any(u.rpartition("-")[0] != mid for u in teams)
    ):
        raise ValueError("Round and players must belong to the captured map")
    for t, native in zip(times, raw["frames"]):
        _finite(t)
        players = native["players"]
        if (
            len(players) != len(teams)
            or {p["player_uid"] for p in players} != teams.keys()
        ):
            raise ValueError("Unmatched native roster")
    for o in obs.values():
        _finite(o["video_ms"])
    claimed = set()
    for group in ("accepted", "conflicts"):
        for window in previous.get(group, ()):
            player = window["player_uid"]
            for point in window["points"]:
                t = _finite(point["video_ms"])
                if t not in index or player not in teams:
                    raise ValueError("Unmatched review claim")
                claimed.add((player, t))
    return claimed


def _continuous_reset(raw, timeline, boundary):
    """Check decoded frames between detector ticks, including confirmation."""
    frames, times, index, _, _, ticks, _ = timeline
    onset = bisect_left(ticks, boundary["video_ms"])
    a = index[ticks[onset - 3]]
    b = index[boundary["confirmed_ms"][-1]]
    if replay_overlap(raw, times[a], times[b]):
        return False
    return all(
        valid_minimap_frame(frames[i]) and valid_minimap_frame(raw["frames"][i])
        for i in range(a, b + 1)
    ) and all(y - x <= 120 for x, y in pairwise(times[a : b + 1]))


def _unmeasured(player):
    return (
        not player.get("observation_ids")
        and not player.get("identity_support_ids")
        and player.get("position_source") not in ("observed", "tracked")
        and player.get("identity_status") != "assigned"
    )


def _invalid_cells(raw, timeline, rows, ev, claimed, boundary, entry):
    interval = _supported_span(raw, timeline, entry, boundary, withdrawal_only=True)
    if not interval:
        return
    a, b, _ = interval
    frames, times, index, *_ = timeline
    uid = entry["uid"]
    stop = index[boundary["video_ms"]]
    if (
        stop <= a + 1
        or uid in relocated_players(raw, times[a], times[b])
        or any((uid, times[i]) in claimed for i in range(a, b + 1))
        or any(not exclusive_guide(raw, rows[i], i, uid, ev) for i in (a, b))
        or any(
            ev.detection(times[i], entry[side]).get("shared_uids")
            for i, side in ((a, "left"), (b, "right"))
        )
        or not native_window(
            raw, rows, {uid}, a, b, target=uid, output=(times[a + 1], times[stop - 1])
        )
    ):
        return
    native = [
        next(p for p in f["players"] if p["player_uid"] == uid)
        for f in raw["frames"][a : b + 1]
    ]
    if native[0]["life_state"] != "alive" or native[-1]["life_state"] != "unknown":
        return
    for i, player in enumerate(native, a):
        route_player = rows[i][uid]
        if (
            protected_player(route_player)
            or player.get("identity_conflict")
            or any(p.get("boundary_reason") for p in (player, route_player))
            or (i > a and player.get("break_before"))
            or player.get("life_segment_id") != route_player.get("life_segment_id")
            or player.get("rejected_observation_ids")
            or route_player.get("rejected_observation_ids")
        ):
            return

    # A route can omit an independent measurement still present in the
    # native capture. Never invalidate such a cell or a post-reset frame.
    for i in range(a + 1, stop):
        if _unmeasured(native[i - a]):
            yield dict(
                player_uid=uid,
                video_ms=times[i],
                round_uid=frames[i]["round_uid"],
                reason="cross_round_interpolation",
                reset_ms=boundary["video_ms"],
                left_ms=entry["start"],
                right_ms=entry["end"],
                support_ids=[entry["left"], entry["right"]],
                partial_ms=list(boundary.get("partial_ms", ())),
            )


def inspect_crossings(raw, route, *, previous):
    """Return invalid cells on the original PTS grid without mutating the inputs.

    Keep these cells in any evaluation denominator. A caller can withhold
    their position while retaining the frame, life state and evidence.
    """
    timeline = observer_timeline(raw, route)
    claimed = _checked_claims(raw, route, previous, timeline)
    frames, _, _, teams, *_ = timeline
    boundary = reset_boundary(raw["observations"], teams.values(), include_partial=True)
    if not boundary or not _continuous_reset(raw, timeline, boundary):
        return []
    entries = crossings(route, raw, boundary)
    if not entries:
        return []
    rows = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    evidence = portrait_evidence(raw)
    invalid = [
        cell
        for entry in entries
        for cell in _invalid_cells(
            raw, timeline, rows, evidence, claimed, boundary, entry
        )
    ]
    return sorted(invalid, key=lambda cell: (cell["video_ms"], cell["player_uid"]))
