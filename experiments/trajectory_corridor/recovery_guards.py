"""Shared V2 evidence restrictions for offline position estimates."""

from src.vod_enrichment.trajectory_alternative_guards import WindowEvidence


def portrait_evidence(raw):
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    return WindowEvidence(raw, teams)


def relocated_players(raw, start, end):
    """A relocation can occur at any point between its two detections."""
    return {
        event["player_uid"]
        for field in ("visual_relocations", "possible_visual_relocations")
        for event in raw.get(field, ())
        if event["video_ms"] >= start
        and event.get("previous_video_ms", event["video_ms"]) <= end
    }
