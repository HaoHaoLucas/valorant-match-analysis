"""Synthetic contacts and abstention cases for stationary icon recovery."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import long_interpolation as recovery


@pytest.fixture
def recording(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(recovery, "load", lambda *_: surface)
    roster = [dict(player_uid="p", team_uid="A", agent="neon")]
    frames = []
    ticks = []
    for i in range(130):
        # A static background feature survives after the target reappears.
        icon = [75, 70]
        point = [20 + 0.2 * i, 40]
        fake = 10 <= i < 70
        state = dict(
            player_uid="p",
            position=icon if fake else point,
            position_source="interpolated" if fake else "observed",
            identity_status="ambiguous" if fake else "assigned",
            life_state="alive",
            observation_ids=[] if fake else [f"track{i}"],
        )
        header = dict(round_uid="r", video_ms=100 * i, view_valid=True)
        frames.append(dict(header, players=[state]))
        ticks.append(
            dict(
                header,
                detections=[
                    dict(
                        detection_id=f"map{i}",
                        center_plot=icon,
                        visual_team_uid="B",
                        detector_score=0.9,
                    ),
                    dict(
                        detection_id=f"track{i}",
                        center_plot=point,
                        visual_team_uid="A",
                        visual_identity_scores={"p": 0.1 if fake else 0.95},
                        detector_score=0.8,
                    ),
                ],
            )
        )
    provenance = dict(media_sha256="abc", matched_replay_positions_used=False)
    raw = dict(
        frames=deepcopy(frames),
        observations=ticks,
        map_uid="m",
        roster=roster,
        provenance=provenance,
    )
    route = dict(
        frames=frames, map_uid="m", roster=roster, provenance=dict(upstream=provenance)
    )
    source = dict(map_id="m", map_name="lotus", media_sha256="abc")
    return raw, route, source


def test_reconstructs_with_native_times_without_editing_originals(recording):
    raw, route, source = recording
    before = deepcopy(recording)
    (plan,) = recovery.proposals(raw, route, source)
    assert plan["player_uid"] == "p"
    assert plan["start_ms"] == 1000 and plan["end_ms"] == 6900
    assert plan["measured_ticks"] == 60
    assert [r["video_ms"] for r in plan["points"]] == list(range(1000, 7000, 100))
    for r in plan["points"]:
        assert dist(r["position"], [20 + 0.002 * r["video_ms"], 40]) < 1e-6
    assert recording == before


def test_short_opening_recovers_from_one_supported_exit(recording):
    raw, route, source = recording
    for f in route["frames"][:10]:
        f["players"][0]["position"] = [75, 70]
    (plan,) = recovery.proposals(raw, route, source)
    assert plan["start_ms"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "death",
        "life",
        "cut",
        "replay",
        "relocation",
        "verified",
        "gap",
        "team",
        "missing_exit",
        "suppressed_exit",
        "missing_static",
        "normal_walk",
        "no_map",
        "wall",
        "bind",
        "named_conflict",
    ],
)
def test_rejects_unsafe_or_unsupported_alternatives(recording, fault, monkeypatch):
    raw, route, source = recording
    f = route["frames"][40]
    p = f["players"][0]
    ticks = raw["observations"]
    if fault == "death":
        p["life_state"] = "dead"
    elif fault == "life":
        p["life_segment_id"] = "alive2"
        route["frames"][39]["players"][0]["life_segment_id"] = "alive1"
    elif fault == "cut":
        f["validity"] = {"cut": True}
    elif fault == "replay":
        f["broadcast_replay"] = True
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [dict(player_uid="p", video_ms=3000)]
    elif fault == "verified":
        p["verified_displacement"] = True
    elif fault == "gap":
        del ticks[20:51]
    elif fault == "team":
        for tick in ticks[:70]:
            tick["detections"][1]["visual_team_uid"] = "B"
    elif fault == "missing_exit":
        for tick in ticks[70:]:
            tick["detections"][1]["visual_identity_scores"] = {}
    elif fault == "suppressed_exit":
        for tick in ticks[70:]:
            tick["detections"][1]["suppressed_uids"] = ["p"]
    elif fault == "missing_static":
        for tick in ticks[70:]:
            tick["detections"].pop(0)
    elif fault == "normal_walk":
        route["frames"][70]["players"][0]["position"] = [76, 70]
        for f in route["frames"][71:]:
            f["players"][0]["position"] = [77, 70]
    elif fault == "no_map":
        monkeypatch.setattr(recovery, "load", lambda *_: None)
    elif fault == "wall":
        recovery.load(None, None).walk[:, 55:58] = False
    elif fault == "bind":
        source["map_name"] = "Bind"
    elif fault == "named_conflict":
        ticks[40]["detections"][0]["named_pov_evidence"] = {"player_uid": "p"}
    assert recovery.proposals(*recording) == []


def test_equal_remote_paths_do_not_depend_on_detection_order(recording):
    raw, route, source = recording
    for i, tick in enumerate(raw["observations"][10:70], 10):
        d = tick["detections"][1]
        h = min(5, 0.3 * (i - 10), 0.3 * (69 - i))
        d["center_plot"] = [20 + 0.2 * i, 40 + h]
        tick["detections"].append(
            dict(d, center_plot=[20 + 0.2 * i, 40 - h], detection_id=f"other{i}")
        )
    assert recovery.proposals(*recording) == []
    for tick in raw["observations"]:
        tick["detections"].reverse()
    assert recovery.proposals(*recording) == []


@pytest.mark.parametrize(
    "fault", ["time", "roster", "media", "round", "leak", "duplicate"]
)
def test_mismatched_inputs_fail_closed(recording, fault):
    raw, route, source = recording
    if fault == "time":
        raw["frames"][0]["video_ms"] += 1
    elif fault == "roster":
        raw["roster"] = []
    elif fault == "media":
        source["media_sha256"] = "other"
    elif fault == "round":
        raw["observations"][25]["round_uid"] = "other"
    elif fault == "duplicate":
        raw["observations"].insert(1, raw["observations"][0])
    else:
        raw["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError):
        recovery.proposals(*recording)


def test_continuous_window_can_bridge_short_coordinate_gap(recording):
    raw, route, source = recording
    for i in [24, 25, 26, 27]:
        route["frames"][i]["players"][0]["position"] = None
    (plan,) = recovery.proposals(*recording)
    assert {p["video_ms"] for p in plan["points"]} == set(range(1000, 7000, 100))
    route["frames"][26]["view_valid"] = False
    assert recovery.proposals(*recording) == []


def test_relocation_landing_after_the_window(recording):
    raw, route, source = recording
    raw["possible_visual_relocations"] = [
        dict(player_uid="p", previous_video_ms=6500, video_ms=8000)
    ]
    assert not recovery.proposals(raw, route, source)
