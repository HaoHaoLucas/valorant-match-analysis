"""A boundary signal alone must not erase a legitimate observation."""

from copy import deepcopy
from math import dist

import pytest

from . import surface_portrait as rule


class Surface:
    def distance_at(self, point):
        return 1.5 if point[0] > 60 else 0


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(rule, "load", lambda *_: Surface())
    roster = [
        dict(player_uid=u, team_uid="a", agent=agent)
        for u, agent in (("p", "phoenix"), ("q", "sage"))
    ]
    frames, ticks = [], []
    for i in range(31):
        stamp = dict(round_uid="r", video_ms=i * 70, view_valid=True)
        players = [
            dict(
                player_uid="p",
                life_state="alive",
                observation_ids=[f"icon{i}"],
                position_source="observed",
                position=[80, 50],
            ),
            dict(
                player_uid="q",
                life_state="alive",
                observation_ids=[],
                position=[41, 45],
            ),
        ]
        det = dict(
            visual_team_uid="a",
            detector_score=0.9,
            visual_identity_scores={"p": 0.95, "q": 0.02},
        )
        ticks.append(
            dict(
                stamp,
                detections=[
                    dict(det, detection_id=f"icon{i}", center_plot=[80, 50]),
                    dict(det, detection_id=f"p{i}", center_plot=[10 + 0.3 * i, 12]),
                ],
            )
        )
        frames.append(dict(stamp, players=players))
    provenance = dict(media_sha256="abc", matched_replay_positions_used=False)
    raw = dict(
        frames=deepcopy(frames),
        roster=roster,
        observations=ticks,
        map_uid="m",
        provenance=provenance,
    )
    return (
        raw,
        dict(
            frames=frames,
            roster=roster,
            map_uid="m",
            provenance=dict(upstream=provenance),
        ),
        dict(map_name="breeze", map_id="m", media_sha256="abc"),
    )


def test_native_path_preserves_inputs(capture):
    original = deepcopy(capture)
    (plan,) = rule.proposals(*capture)
    assert capture == original
    assert plan["player_uid"] == "p"
    assert [p["video_ms"] for p in plan["points"]] == [i * 70 for i in range(31)]
    assert all(
        dist(p["position"], [10 + i * 0.3, 12]) < 0.01
        for i, p in enumerate(plan["points"])
    )


def test_follow_an_unobserved_prefix_to_the_cut(capture):
    raw, r, s = capture
    for frame in r["frames"][:8]:
        frame["players"][0].update(
            position=[10, 12], position_source="prior_only", observation_ids=[]
        )
    for seq in (r["frames"], raw["frames"], raw["observations"]):
        seq[-1]["cut"] = True
    (window,) = rule.proposals(raw, r, s)
    assert window["start_ms"] == 0 and window["end_ms"] == 2030


@pytest.mark.parametrize(
    "fault",
    [
        "surface",
        "border",
        "two_frames",
        "moving",
        "immobile",
        "claimed",
        "suppressed",
        "name",
        "pov",
        "shared",
        "arc",
        "ambiguous",
        "tie",
        "no_votes",
        "no_scores",
        "drift",
        "cut",
        "detector_cut",
        "replay",
        "life",
        "native_life",
        "protected",
        "relocation",
        "team",
        "bind",
        "hole",
        "prior_far",
        "duplicate",
        "raw_protected",
        "no_marker_observations",
    ],
)
def test_require_independent_evidence(capture, monkeypatch, fault):
    raw, r, s = capture
    frames = r["frames"]
    ticks = raw["observations"]
    if fault == "surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    if fault == "border":
        monkeypatch.setattr(
            Surface, "distance_at", lambda self, xy: 0.7 if xy[0] > 60 else 0
        )
    if fault == "two_frames":
        for f in frames[:-2]:
            f["players"][0]["position"] = [11, 12]
    if fault == "moving":
        frames[6]["players"][0]["position"] = [71, 51]
    if fault == "cut":
        frames[14]["cut"] = True
    if fault == "detector_cut":
        ticks[15]["validity"] = {"cut": True}
    if fault == "replay":
        ticks[15]["broadcast_replay"] = True
    if fault == "life":
        frames[15]["players"][0]["life_state"] = "dead"
    if fault == "native_life":
        for i, f in enumerate(raw["frames"]):
            f["players"][0]["life_segment_id"] = int(i >= 15)
    if fault == "protected":
        frames[6]["players"][0]["provenance"] = {"human_confirmed": True}
    if fault == "raw_protected":
        raw["frames"][20]["players"][0]["verified_displacement"] = True
    if fault == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", previous_video_ms=1200, video_ms=2300)
        ]
    if fault == "team":
        raw["minimap_team_uid"] = "a"
    if fault == "bind":
        s["map_name"] = "bind"
    if fault == "prior_far":
        frames[0]["players"][0]["position"] = [30, 35]
    if fault == "no_marker_observations":
        for f in frames:
            f["players"][0]["observation_ids"] = []
    for i, t in enumerate(ticks):
        d = t["detections"][1]
        if fault == "immobile":
            d["center_plot"] = [12, 12]
        if fault == "claimed":
            frames[i]["players"][1]["observation_ids"] = [d["detection_id"]]
        if fault == "suppressed":
            d["suppressed_uids"] = ["p"]
        if fault == "name" and i == 20:
            t["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
        if fault == "pov":
            d["pov_uids"] = ["q"]
        if fault == "shared":
            d["shared_uids"] = ["q"]
        if fault == "arc":
            d["native_arc_evidence"] = {"team_uid": "b"}
        if fault == "ambiguous" and i == 13:
            t["detections"].append(dict(d, detection_id="other", center_plot=[20, 25]))
        if fault == "tie":
            d["visual_identity_scores"] = {"p": 0.91, "q": 0.91}
        if fault == "no_votes":
            d["visual_identity_scores"] = {"p": 0.1}
        if fault == "no_scores":
            d.pop("visual_identity_scores")
        if fault == "drift" and i == 20:
            d["center_plot"] = [39, 40]
        if fault == "hole" and 9 <= i <= 15:
            t["detections"].pop()
        if fault == "duplicate":
            d["detection_id"] = "same"
    assert not rule.proposals(raw, r, s)
