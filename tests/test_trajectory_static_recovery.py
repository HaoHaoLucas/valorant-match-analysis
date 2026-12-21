"""Independent stationary-mark recovery and its conservative rejection cases."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import Floor, example
from src.vod_enrichment.trajectory_static_recovery import repair


def _box(oid, xy, uid="target", team="A", score=0.96):
    return dict(
        detection_id=oid,
        center_plot=xy,
        visual_team_uid=team,
        visual_identity_scores={uid: score},
        detector_score=0.92,
    )


def _sample(covered):
    raw, route, source = example()
    template = route["frames"][0]
    frames = route["frames"] = []
    observations = raw["observations"] = []
    for i in range(70):
        t = i * 100
        frame = deepcopy(template)
        frame["video_ms"] = t
        frames.append(frame)
        p, peer, other = frame["players"]
        other.update(position=None, observation_ids=[])
        peer.update(position=[25, 30], observation_ids=[f"peer{i}"])
        boxes = [_box(f"peer{i}", [25, 30], "peer")]
        xy = [25 + max(0, i - 30) * 0.15, 30]
        if 10 <= i < 60:
            p.update(
                position=[75, 80], observation_ids=[f"false{i}"], break_before=i == 10
            )
            boxes.append(_box(f"false{i}", [75, 80], team=None, score=0.03))
            if not covered or i >= 30:
                boxes.append(_box(f"free{i}", xy))
        else:
            p.update(position=xy, observation_ids=[f"target{i}"], break_before=i == 60)
            boxes.append(_box(f"target{i}", xy))
        observations.append(dict(video_ms=t, view_valid=True, detections=boxes))
    raw["frames"] = deepcopy(frames)
    for frame in raw["frames"]:
        for player in frame["players"]:
            player.pop("break_before", None)
    return raw, route, source


@pytest.mark.parametrize("covered", [False, True])
def test_recover_only_the_detached_island(covered):
    raw, route, source = _sample(covered)
    original = deepcopy(route)
    frozen = deepcopy(raw)
    report = repair(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 50
    (window,) = report["windows"]
    assert window["reason"] == (
        "static_separating_centers" if covered else "static_independent_centers"
    )
    assert window["foreground"] == (["peer"] if covered else [])
    assert window["status"] == "accepted"
    assert raw == frozen
    for i, (before, after) in enumerate(
        zip(original["frames"], route["frames"], strict=True)
    ):
        assert before["players"][1:] == after["players"][1:]
        if not 10 <= i < 60:
            assert before == after
            continue
        p = after["players"][0]
        assert p["position"][0] == pytest.approx(25 + max(0, i - 30) * 0.15, abs=0.2)
        assert p["position_source"] == "extrapolated"
        assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
        assert p["rejected_observation_ids"] == [f"false{i}"]
        assert not set(window["rejected_roots"]).intersection(p["support_ids"])
        assert p["break_before"] == (i == 10)
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "defect",
    [
        "cut",
        "dead",
        "native_break",
        "manual",
        "displacement",
        "segment",
        "other_support",
        "named",
        "fork",
        "competing",
        "team",
        "weak",
        "scope",
        "no_reset",
        "peer_lost",
        "stale_support",
    ],
)
def test_veto_the_entire_estimate(defect):
    raw, route, source = _sample(defect == "peer_lost")
    frames = route["frames"]
    observations = raw["observations"]
    p = frames[37]["players"][0]
    if defect == "cut":
        raw["frames"][37]["cut"] = True
    elif defect == "dead":
        p["life_state"] = "dead"
    elif defect == "native_break":
        raw["frames"][37]["players"][0]["break_before"] = True
    elif defect == "manual":
        p["provenance"] = dict(human_confirmed=True)
    elif defect == "displacement":
        p["verified_displacement"] = True
    elif defect == "segment":
        frames[60]["players"][0]["life_segment_id"] = 2
    elif defect == "other_support":
        frames[-1]["players"][1]["identity_support_ids"] = [
            f"free{i}" for i in range(34, 44)
        ]
    elif defect == "named":
        observations[35]["detections"][-1]["named_pov_evidence"] = dict(
            player_uid="target"
        )
    elif defect == "fork":
        observations[58]["detections"].append(_box("indistinguishable", [29.5, 30]))
    elif defect == "competing":
        observations[40]["detections"].append(_box("elsewhere", [12, 10]))
    elif defect == "team":
        for obs in observations[10:60]:
            obs["detections"][1]["visual_team_uid"] = "A"
    elif defect == "weak":
        for obs in observations[10:60]:
            obs["detections"][-1]["visual_identity_scores"] = {"target": 0.05}
    elif defect == "scope":
        source["minimap_team_uid"] = "A"
    elif defect == "no_reset":
        frames[60]["players"][0]["break_before"] = False
    elif defect == "peer_lost":
        frames[16]["players"][1]["life_state"] = "dead"
    elif defect == "stale_support":
        frames[-1]["players"][1]["support_ids"] = ["false26"]
    before = deepcopy(route)
    result = repair(raw, route, source, surface=Floor())
    assert not result["applied_cells"]
    assert route == before
