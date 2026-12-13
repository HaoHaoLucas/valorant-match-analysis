"""Shared vetoes for changes to an already solved observer route."""

from bisect import bisect_left

from .alignment import valid_minimap_frame
from .trajectory_v2 import detection_eligibility


def protected_player(player):
    """Reviewed positions and verified movement or life events are immutable."""
    return bool(
        (player.get("provenance") or {}).get("human_confirmed")
        or player.get("verified_life_return")
        or player.get("verified_displacement")
    )


class WindowEvidence:
    """Retain explicit exclusions even for partially archived V2 observations."""

    def __init__(self, raw, teams):
        self.teams = teams
        self.records = {}
        barriers = {
            f["video_ms"] for f in raw.get("frames", ()) if not valid_minimap_frame(f)
        }
        for tick in raw.get("observations", ()):
            t = tick["video_ms"]
            if not valid_minimap_frame(tick):
                barriers.add(t)
                continue
            eligible = detection_eligibility(tick, teams)
            for det in tick["detections"]:
                oid = det["detection_id"]
                # An ID reused by two live detections cannot identify either one.
                self.records[oid] = (
                    None if oid in self.records else (t, det, eligible.get(oid, teams))
                )
        self.barriers = sorted(barriers)

    def blocked(self, start, end):
        i = bisect_left(self.barriers, start)
        return i < len(self.barriers) and self.barriers[i] <= end

    def detection(self, t, oid):
        record = self.records.get(oid)
        return record[1] if record and record[0] == t else None

    def allows(self, t, oid, uid, *, allow_missing=False):
        if oid not in self.records:
            return allow_missing
        d = self.detection(t, oid)
        if d is None:
            return False
        team = self.teams[uid]
        return (
            uid in self.records[oid][2]
            and d.get("visual_team_uid") in (None, team)
            and d.get("native_arc_evidence", {}).get("team_uid", team) == team
            and d.get("named_pov_evidence", {}).get("player_uid", uid) == uid
            and ("pov_uids" not in d or uid in d["pov_uids"])
            and (not d.get("shared_uids") or uid in d["shared_uids"])
        )
