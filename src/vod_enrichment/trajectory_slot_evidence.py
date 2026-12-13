"""Common checks for a disputed roster-completion mark on the native timeline."""

from dataclasses import dataclass
from itertools import groupby
from math import dist
from statistics import median

from .trajectory_team_paths import observer_timeline, valid_point
from .trajectory_visual_trials import transform


@dataclass(frozen=True)
class SlotWindow:
    timeline: tuple
    slot: int
    states: list
    start: int
    stop: int
    weak: list
    scale: float

    @property
    def uid(self):
        return self.states[self.start]["player_uid"]


def _suspect(states, times, a, b, obs, team):
    if not 150 <= times[b] - times[a] <= 1000:
        return []
    weak = []
    for i in range(a, b + 1):
        p = states[i]
        if (
            not valid_point(p.get("position"))
            or p.get("identity_status") != "ambiguous"
            or p.get("position_source") not in ("tracked", "interpolated")
            or p.get("boundary_reason")
            or (i > a and p.get("break_before"))
            or p.get("position_region")
            or p.get("identity_support_ids")
            or p.get("rejected_observation_ids")
            or p.get("position_candidates")
            or p.get("provenance", {}).get("human_confirmed")
        ):
            return []
        ids = p.get("observation_ids", ())
        if not ids:
            continue
        t = times[i]
        matches = [
            d for d in obs.get(t, {}).get("detections", ()) if d["detection_id"] in ids
        ]
        if len(ids) != 1 or len(matches) != 1:
            return []
        d = matches[0]
        if (
            d.get("visual_team_uid") != team
            or p["player_uid"] in d.get("suppressed_uids", ())
            or not d.get("center_px")
            or dist(d["center_plot"], p["position"]) > 0.25
            or max(d.get("visual_identity_scores", {}).values(), default=1) >= 0.10
            or "pov_uids" in d
            or any(
                d.get(k)
                for k in (
                    "shared_uids",
                    "native_arc_evidence",
                    "named_pov_evidence",
                    "casualty_evidence",
                    "mirror_candidate",
                )
            )
        ):
            return []
        weak.append((t, d))
    if len(weak) < 4 or weak[0][0] != times[a] or weak[-1][0] != times[b]:
        return []
    center = [median(v["center_plot"][ax] for t, v in weak) for ax in range(2)]
    if any(dist(p["position"], center) > 0.5 for p in states[a : b + 1]):
        return []
    return weak


def slot_windows(raw, routes, surface, source, timeline):
    """Reject unregistered, shared, confirmed or moving observations before decoding."""
    if (
        surface is None
        or raw.get("minimap_team_uid") is not None
        or routes.get("minimap_team_uid") is not None
    ):
        return
    if (
        not source
        or not (source.get("registration") or {}).get("homography")
        or not source["registration"].get("rect")
        or not source.get("media_sha256")
        or raw.get("provenance", {}).get("media_sha256") != source.get("media_sha256")
    ):
        return
    if not raw.get("roster") or any(
        not p.get("agent") or p["agent"].casefold() == "yoru" for p in raw["roster"]
    ):
        return
    if not any(
        p.get("method") == "v2_last_team_slot"
        for f in routes["frames"]
        for p in f["players"]
    ):
        return
    rect = source["registration"]["rect"]
    diameter = source.get("avatar_diameter_px")
    if (
        not isinstance(diameter, (float, int))
        or diameter != raw.get("avatar_diameter_px")
        or not 14 <= diameter <= 26
        or len(rect) != 4
        or not all(isinstance(x, int) for x in rect)
        or min(rect[2:]) < 4 * diameter
    ):
        return
    timeline = timeline or observer_timeline(raw, routes)
    fs, times, index, teams, obs, ticks, barriers = timeline
    for slot, m in enumerate(fs[0]["players"]):
        uid = m["player_uid"]
        states = [f["players"][slot] for f in fs]
        for eligible, run in groupby(
            range(len(fs)), lambda i: states[i].get("method") == "v2_last_team_slot"
        ):
            if not eligible:
                continue
            g = list(run)
            a, b = g[0], g[-1]
            weak = _suspect(states, times, a, b, obs, teams[uid])
            if not weak:
                continue
            if any(
                dist(
                    transform(d["center_px"], source["registration"]), d["center_plot"]
                )
                > 0.25
                for _, d in weak
            ):
                continue
            yield SlotWindow(timeline, slot, states, a, b, weak, 18 / diameter)
