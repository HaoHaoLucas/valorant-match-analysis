"""Original detector ticks must independently support both identities."""

from copy import deepcopy

import pytest
from .test_mirrored_brackets import example as example
from .mirror_path_evidence import evaluate


@pytest.fixture
def data(example):
    route, source = example
    source.update(media_sha256="video")
    route.update(asset_id="asset")
    for i in range(61, 64):
        f = deepcopy(route["frames"][-1])
        f["video_ms"] = i * 100
        f["players"][0]["observation_ids"] = [f"lost-{i}"]
        route["frames"].append(f)
    obs = []
    for i, f in enumerate(route["frames"]):
        det = dict(
            detection_id=f"rival-{i}",
            detector_score=0.9,
            center_plot=[50, 50],
            visual_identity_scores={"rival": 0.9},
            visual_team_uid="b",
        )
        if i == 40:
            det.update(visual_identity_scores={"lost": 0.9}, visual_team_uid="a")
        if i >= 60:
            det.update(
                detection_id=f"lost-{i}",
                center_plot=[15, 50],
                visual_identity_scores={"lost": 0.9},
                visual_team_uid="a",
            )
        obs.append(
            dict(
                video_ms=f["video_ms"],
                round_uid=f["round_uid"],
                view_valid=True,
                detections=[det],
            )
        )
    raw = dict(
        map_uid="m",
        roster=route["roster"],
        asset_id="asset",
        observations=obs,
        provenance={"matched_replay_positions_used": False, "media_sha256": "video"},
    )
    return raw, route, source


def test_raw_confirmation_keeps_points_separate(data):
    original = deepcopy(data)
    (plan,) = evaluate(*data)
    assert plan["identity_evidence"] == dict(
        rival_before=6, rival_after=6, rival_color=12, target_color=1, return_color=4
    )
    assert data == original


@pytest.mark.parametrize(
    "reason", ["crossing", "sustained", "weak", "return", "tip", "color", "cut"]
)
def test_abstain(data, reason):
    obs = data[0]["observations"]
    if reason == "crossing":
        obs[40]["detections"].append(
            dict(obs[39]["detections"][0], detection_id="another")
        )
    if reason == "sustained":
        for i in (39, 41):
            obs[i]["detections"] = [dict(obs[40]["detections"][0], detection_id=str(i))]
    if reason == "weak":
        for row in obs[41:]:
            row["detections"][0]["detector_score"] = 0.5
    if reason == "return":
        obs.pop()
        obs.pop()
    if reason == "tip":
        obs[40]["detections"][0]["detection_id"] = "another"
    if reason == "color":
        for row in obs[:60]:
            row["detections"][0]["visual_team_uid"] = None
    if reason == "cut":
        obs[61]["cut"] = True
    assert evaluate(*data) == []


@pytest.mark.parametrize("reason", ["media", "round", "duplicate", "positions"])
def test_unbound(data, reason):
    raw = data[0]
    if reason == "media":
        raw["provenance"]["media_sha256"] = "another"
    if reason == "positions":
        raw["provenance"]["matched_replay_positions_used"] = True
    if reason == "round":
        raw["observations"][30]["round_uid"] = "m-r002"
    if reason == "duplicate":
        raw["observations"].append(raw["observations"][-1])
    with pytest.raises(ValueError):
        evaluate(*data)
