from copy import deepcopy
from itertools import pairwise
from math import dist

import pytest

from .global_assignment import proposals


def _capture():
    roster = [
        dict(player_uid="target", team_uid="A", agent="yoru"),
        dict(player_uid="peer", team_uid="A", agent="sage"),
    ]
    upstream = dict(media_sha256="abc", matched_replay_positions_used=False)
    native, frames, ticks = [], [], []
    for i in range(45):
        stamp = dict(round_uid="round", video_ms=i * 100, view_valid=True)
        native.append(
            dict(
                stamp,
                players=[
                    dict(player_uid="target", life_state="alive"),
                    dict(player_uid="peer", life_state="alive"),
                ],
            )
        )
        moving = [10 + 0.3 * i, 50]
        fixed = [80, 40]
        outer = i <= 4 or i >= 38
        claimed = outer or 12 <= i <= 30
        key = f"{i}-move" if outer else f"{i}-still"
        player = dict(
            player_uid="target",
            life_state="alive",
            position=moving if outer else fixed,
            position_source="observed" if claimed else "prior_only",
            identity_status="assigned" if claimed else "ambiguous",
            observation_ids=[key] if claimed else [],
        )
        peer = dict(player_uid="peer", position=[28, 70], observation_ids=[])
        frames.append(dict(stamp, players=[player, peer]))
        ds = []
        for tag, point in [("move", moving), ("still", fixed)]:
            ds.append(
                dict(
                    center_plot=point,
                    detection_id=f"{i}-{tag}",
                    visual_identity_scores={"target": 0.96, "peer": 0.02},
                    detector_score=0.9,
                    visual_team_uid="A",
                )
            )
        ticks.append(dict(stamp, detections=ds))
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=upstream)
    )
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=native,
        observations=ticks,
        provenance=upstream,
    )
    return raw, route, dict(media_sha256="abc", map_id="m", map_name="sunset")


def test_dual_portrait_keeps_motion_and_native_grid():
    raw, route, source = _capture()
    for tick in raw["observations"][16:22]:
        del tick["detections"][0]
    original = deepcopy((raw, route, source))
    (window,) = proposals(raw, route, source)
    assert original == (raw, route, source)
    assert window["player_uid"] == "target"
    assert window["duplicate_ticks"] == 27
    assert [p["video_ms"] for p in window["points"]] == list(range(500, 3800, 100))
    for p in window["points"]:
        assert p["position"] == pytest.approx([10 + p["video_ms"] * 0.003, 50])
    assert all(
        dist(p["position"], q["position"]) <= 0.8 for p, q in pairwise(window["points"])
    )


def test_other_player_death_does_not_break_this_track():
    raw, route, source = _capture()
    for i, tick in enumerate(raw["observations"]):
        tick["segment_id"] = 1 if i < 20 else 2
        if i >= 20:
            raw["frames"][i]["players"][1]["life_state"] = "dead"
            route["frames"][i]["players"][1]["life_state"] = "dead"
    assert len(proposals(raw, route, source)) == 1


def test_competing_moving_path_and_interior_jump_abstain():
    raw, route, source = _capture()
    raw["observations"][22]["detections"][0]["center_plot"] = [21, 50]
    assert proposals(raw, route, source) == []


def test_single_switch_is_insufficient():
    raw, route, source = _capture()
    for tick in raw["observations"][38:]:
        tick["detections"][0]["visual_team_uid"] = "B"
    assert proposals(raw, route, source) == []


@pytest.mark.parametrize(
    "fault",
    [
        "claimed",
        "wrong_team",
        "tie",
        "sparse",
        "competing",
        "single",
        "unsupported_return",
    ],
)
def test_ambiguous_or_unavailable_observations_abstain(fault):
    raw, route, source = _capture()
    for i in range(5, 38):
        ds = raw["observations"][i]["detections"]
        if fault == "claimed":
            route["frames"][i]["players"][1]["observation_ids"] = [
                ds[0]["detection_id"]
            ]
        elif fault == "wrong_team":
            ds[0]["visual_team_uid"] = "B"
        elif fault == "tie":
            ds[0]["visual_identity_scores"]["peer"] = 0.96
        elif fault == "sparse" and 9 <= i <= 34:
            del ds[0]
        elif fault == "competing" and i == 19:
            ds.append(dict(ds[0], detection_id="ambiguous", center_plot=[16, 51]))
        elif fault == "single" and i < 12:
            del ds[1]
    if fault == "unsupported_return":
        del raw["observations"][39:]
    assert proposals(raw, route, source) == []


@pytest.mark.parametrize(
    "fault",
    [
        "cut",
        "raw_cut",
        "detector_cut",
        "nonlive",
        "native_death",
        "life",
        "death",
        "verified",
        "possible",
        "portal",
    ],
)
def test_evidence_boundaries(fault):
    raw, route, source = _capture()
    frame = route["frames"][22]
    actor = frame["players"][0]
    if fault == "cut":
        frame["cut"] = True
    elif fault == "raw_cut":
        raw["frames"][22]["cut"] = True
    elif fault == "detector_cut":
        raw["observations"][22]["cut"] = True
    elif fault == "nonlive":
        frame["validity"] = {"broadcast_replay": True}
    elif fault == "native_death":
        raw["frames"][22]["players"][0]["life_state"] = "dead"
    elif fault == "life":
        actor["life_segment_id"] = "b"
        route["frames"][10]["players"][0]["life_segment_id"] = "a"
    elif fault == "death":
        actor["life_state"] = "dead"
    elif fault == "verified":
        actor["verified_displacement"] = True
    elif fault == "possible":
        raw["possible_visual_relocations"] = [
            dict(player_uid="target", previous_video_ms=3700, video_ms=3900)
        ]
    elif fault == "portal":
        source["map_name"] = "bind"
    assert proposals(raw, route, source) == []


@pytest.mark.parametrize(
    "fault", ["digest", "roster", "timestamp", "round", "repeat", "reference"]
)
def test_reject_unbound_inputs(fault):
    raw, route, source = _capture()
    if fault == "digest":
        source["media_sha256"] = "different"
    elif fault == "roster":
        raw["roster"] = raw["roster"][:1]
    elif fault == "timestamp":
        raw["frames"][7]["video_ms"] += 1
    elif fault == "round":
        raw["observations"][5]["round_uid"] = "other"
    elif fault == "repeat":
        raw["observations"].insert(5, raw["observations"][5])
    elif fault == "reference":
        raw["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError):
        proposals(raw, route, source)
