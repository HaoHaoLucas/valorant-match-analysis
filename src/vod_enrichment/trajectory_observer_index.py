"""Read-only indexes for one validated full-observer round."""

from bisect import bisect_left
from collections import defaultdict
from math import dist
from functools import cached_property
from .alignment import valid_minimap_frame
from .trajectory_team_paths import observer_timeline, valid_point
from .trajectory_v2 import detection_eligibility


class ObserverIndex:
    """Measurements and ownership on one frozen round, indexed by native PTS."""

    def __init__(self, raw, routes, source=None, *, timeline=None):
        self.raw = raw
        self.src = source
        self.timeline = timeline or observer_timeline(raw, routes)
        (
            self.frames,
            self.times,
            self.index,
            self.teams,
            self.obs,
            self.ot,
            self.barriers,
        ) = self.timeline
        self.tm = dict(zip(self.times, self.frames, strict=True))
        self.roster = {p["player_uid"]: p for p in routes["roster"]}
        self.slots = {
            p["player_uid"]: i for i, p in enumerate(self.frames[0]["players"])
        }
        self.spk = {
            float(t): s for t, s in raw.get("spike_carrier_samples", {}).items() if s
        }
        self.dets = {}
        self.eligibility = {}
        for t, tick in self.obs.items():
            self.eligibility.update(detection_eligibility(tick, self.teams))
            for d in tick["detections"]:
                oid = d["detection_id"]
                if not oid or oid in self.dets:
                    raise ValueError("Detection IDs must be unique within a round")
                self.dets[oid] = t, d
        self.owners = defaultdict(list)
        for f in self.frames:
            for state in f["players"]:
                for oid in state.get("observation_ids", ()):
                    self.owners[oid].append(state["player_uid"])

    @cached_property
    def secondary_users(self):
        """References can reach a free detection from earlier or later frames."""
        users = defaultdict(set)
        for frame in self.frames:
            for state in frame["players"]:
                for field in ("support_ids", "identity_support_ids", "native_neighbor_ids"):
                    for oid in state.get(field, ()):
                        if not self.owners.get(oid):
                            users[oid].add(state["player_uid"])
        return users

    def available_center(self, uid, oid):
        """A second portrait must be independent of all other player tracks."""
        return (
            oid in self.dets
            and not self.owners.get(oid)
            and all(v == uid for v in self.secondary_users.get(oid, ()))
        )

    @cached_property
    def retired_centers(self):
        return {
            oid
            for frame in self.frames
            for p in frame["players"]
            for oid in p.get("rejected_observation_ids", ())
        }

    def replacement_center(self, uid, oid):
        """A previous correction must not free a rejected center for reuse."""
        return self.available_center(uid, oid) and oid not in self.retired_centers

    def native_span(self, uid, times):
        """Check original boundaries even if the tracker smoothed over them."""
        segment = None
        for i, t in enumerate(times):
            frame = self.raw["frames"][self.index[t]]
            p = next((q for q in frame.get("players", ()) if q["player_uid"] == uid), None)
            if (
                not p
                or frame.get("cut")
                or p.get("life_state") == "dead"
                or p.get("break_before")
                or p.get("boundary_reason")
                or p.get("verified_displacement")
                or p.get("verified_life_return")
                or p.get("provenance", {}).get("human_confirmed")
                or (i and p.get("life_segment_id") != segment)
            ):
                return False
            segment = p.get("life_segment_id")
        return True

    def player(self, t, uid):
        return self.tm[t]["players"][self.slots[uid]]

    def continuous(self, times, uid, **kwargs):
        return _continuous(self, times, uid, **kwargs)

    def nearby(self, t):
        i = bisect_left(self.ot, t)
        return min(self.ot[max(0, i - 1) : i + 1], key=lambda time: abs(time - t))


def _allowed(scene, uid, oid):
    if oid not in scene.dets or uid not in scene.eligibility.get(oid, scene.teams):
        return False
    d = scene.dets[oid][1]
    return (
        d.get("named_pov_evidence", {}).get("player_uid", uid) == uid
        and (not d.get("shared_uids") or uid in d["shared_uids"])
        and ("pov_uids" not in d or uid in d["pov_uids"])
    )


def _score(d, uid):
    return d.get("visual_identity_scores", {}).get(uid, 0)


def _is_native(d):
    return valid_point(d.get("center_plot")) and not any(
        d.get(k)
        for k in (
            "casualty_evidence",
            "reappearance",
            "pov_uids",
            "native_arc_evidence",
        )
    )


def _root(scene, t, uid, *, peer=False):
    state = scene.player(t, uid)
    if (
        state.get("position_source") != "observed"
        or len(state.get("observation_ids", ())) != 1
    ):
        return False
    oid = state["observation_ids"][0]
    if not _allowed(scene, uid, oid) or (not peer and scene.owners[oid] != [uid]):
        return False
    if peer and any(
        scene.teams.get(other) != scene.teams[uid]
        or scene.player(t, other).get("position_source") != "group_shared"
        for other in scene.owners[oid]
        if other != uid
    ):
        return False
    pts, d = scene.dets[oid]
    return (
        pts == t
        and _is_native(d)
        and d.get("detector_score", 0) >= 0.55
        and _score(d, uid) >= 0.8
        and d.get("visual_team_uid") == scene.teams[uid]
        and valid_point(state.get("position"))
        and dist(state["position"], d["center_plot"]) < 0.01
    )


def _continuous(
    scene, times, uid, *, allow_tracker_break=False, opening=False, conditional=False, allow_region=False
):
    """Never merge across a cut, a life boundary or a plausible relocation."""
    segment = scene.player(times[0], uid).get("life_segment_id")
    previous = times[0]
    allow_unknown = opening and times[0] == scene.times[0]
    for t in times:
        p = scene.player(t, uid)
        if p.get("life_state") == "alive":
            allow_unknown = False
        frame = scene.tm[t]
        if (
            not valid_minimap_frame(frame)
            or "frames" in scene.raw
            and not valid_minimap_frame(scene.raw["frames"][scene.index[t]])
            or frame.get("cut")
            or t - previous > 120
            or (uid, t) in scene.barriers
            or (
                p.get("life_state") != "alive"
                and not (
                    (allow_unknown or conditional)
                    and p.get("life_state") == "unknown"
                    and p.get("conditional_alive") is True
                )
            )
            or p.get("life_segment_id") != segment
            or p.get("provenance", {}).get("human_confirmed")
            or (not allow_region and p.get("position_region"))
            or any(
                p.get(k)
                for k in (
                    "verified_displacement",
                    "verified_life_return",
                    "identity_conflict",
                    "camera_gap_estimate",
                    "rejected_observation_ids",
                )
            )
        ):
            return False
        tick = scene.obs.get(t)
        if tick is not None and (not valid_minimap_frame(tick) or tick.get("cut")):
            return False
        if p.get("break_before") and t > times[0]:
            if not allow_tracker_break or p.get("boundary_reason") not in (
                None,
                "unsupported_prior_reacquisition",
            ):
                return False
            if (
                not p.get("boundary_reason")
                and p.get("method") != "unsupported_identity_prior"
                and scene.player(previous, uid).get("method")
                != "unsupported_identity_prior"
            ):
                return False
        previous = t
    return True
