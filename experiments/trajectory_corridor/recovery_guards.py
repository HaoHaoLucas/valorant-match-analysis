"""Shared V2 evidence restrictions for offline position estimates."""

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import (
    WindowEvidence,
    protected_player,
)

from .mirrored_brackets import _continuous


def portrait_evidence(raw):
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    return WindowEvidence(raw, teams)


def replay_overlap(raw, start, end):
    """Include replay intervals even if the endpoints have stale live flags."""
    return any(
        lo <= end and hi >= start
        for lo, hi in raw.get("broadcast_replay_intervals_ms", ())
    )


def relocated_players(raw, start, end):
    """A relocation can occur at any point between its two detections."""
    return {
        event["player_uid"]
        for field in ("visual_relocations", "possible_visual_relocations")
        for event in raw.get(field, ())
        if event["video_ms"] >= start
        and event.get("previous_video_ms", event["video_ms"]) <= end
    }


def native_window(raw, rows, actors, a, b, *, target=None, output=None):
    """Check the original life timelines and detector-only shot boundaries.

    Evidence may extend beyond the output interval. A named POV can anchor
    an endpoint, but its position cannot be replaced by an estimate.
    """
    frames = raw["frames"][a : b + 1]
    native = [{p["player_uid"]: p for p in f["players"]} for f in frames]
    if any(
        row.keys() != rows[a + i].keys() or len(f["players"]) != len(row)
        for i, (f, row) in enumerate(zip(frames, native))
    ) or not _continuous(frames, native, actors, 0, len(frames) - 1):
        return False
    if any(protected_player(row[u]) for row in native for u in actors):
        return False
    start, end = frames[0]["video_ms"], frames[-1]["video_ms"]
    if replay_overlap(raw, start, end):
        return False
    visible = {f["video_ms"] for f in frames if valid_minimap_frame(f)}
    for tick in raw["observations"]:
        t = tick["video_ms"]
        if not start <= t <= end:
            continue
        if (
            nonlive_frame(tick)
            or tick.get("cut")
            or tick.get("validity", {}).get("cut")
            or (t in visible and not valid_minimap_frame(tick))
        ):
            return False
        if (
            output is not None
            and output[0] <= t <= output[1]
            and any(
                d.get("named_pov_evidence", {}).get("player_uid") == target
                for d in tick.get("detections", ())
            )
        ):
            return False
    return True


def exclusive_guide(raw, row, i, uid, ev):
    """A guide cannot inherit a denied or multiply claimed observation."""
    f = raw["frames"][i]
    players = (*f["players"], *row.values())
    for p in players:
        if p["player_uid"] != uid:
            continue
        if p.get("identity_conflict") or p.get("rejected_observation_ids"):
            return False
        for oid in p.get("observation_ids", ()):
            if not ev.allows(f["video_ms"], oid, uid) or any(
                q["player_uid"] != uid and oid in q.get("observation_ids", ())
                for q in players
            ):
                return False
    return True
