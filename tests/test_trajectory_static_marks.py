"""Regression cases for the opt-in static map symbol experiment."""

from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_v2_evidence as evidence
from src.vod_enrichment.trajectory_static_marks import StaticMarks, recurrent_sites


def example():
    source = dict(asset_id="vod", map_uid="map", coordinate_space="plot_percent")
    ticks = [
        dict(
            video_ms=i * 250,
            round_uid="round",
            view_valid=True,
            detections=[
                dict(
                    detection_id=str(i),
                    center_plot=[14, 29],
                    detector_score=0.4,
                    visual_identity_scores={"a": 0.08, "b": 0.02},
                    identity_scores={"a": 0.08, "b": 0.02},
                )
            ],
        )
        for i in range(110)
    ]
    frames = [
        dict(
            video_ms=i * 1000,
            round_uid="round",
            view_valid=True,
            players=[
                dict(
                    player_uid="a",
                    position=xy,
                    observation_ids=[str(i * 4)],
                    life_state="alive",
                    life_segment_id=1,
                )
            ],
        )
        for i, xy in enumerate([[40, 50], [14, 29], [42, 51], [14, 29], [44, 52]])
    ]
    source["roster"] = [dict(player_uid=p) for p in ("a", "b", "c")]
    provenance = dict(media_sha256="media")
    raw = dict(
        source, observations=ticks, frames=deepcopy(frames), provenance=provenance
    )
    route = dict(source, frames=frames, provenance=dict(upstream=provenance.copy()))
    return raw, route


def test_repeat_rejects_only_the_implicated_portrait():
    raw, route = example()
    marks = StaticMarks(raw, route)
    assert len(marks.sites) == 1
    assert marks.reject_portrait("a", [14.1, 29])
    assert not marks.reject_portrait("b", [14.1, 29])
    assert not marks.reject_portrait("a", [17, 29])
    assert marks.report()["rejected_portraits"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "once",
        "cut",
        "replay",
        "dead",
        "respawn",
        "displacement",
        "life",
        "different",
        "prior",
        "short",
        "strong",
        "invalid",
        "slow",
        "duplicate_times",
        "stationary",
    ],
)
def test_protected_examples(case):
    raw, route = example()
    frame = route["frames"][2]
    player = frame["players"][0]
    if case == "once":
        route["frames"] = route["frames"][:3]
    elif case == "cut":
        frame["cut"] = True
    elif case == "replay":
        frame["validity"] = dict(broadcast_replay=True)
    elif case == "dead":
        player["life_state"] = "dead"
    elif case == "respawn":
        player["verified_life_return"] = True
    elif case == "displacement":
        player["verified_displacement"] = True
    elif case == "life":
        player["life_segment_id"] = 2
    elif case == "different":
        player["player_uid"] = "b"
    elif case == "prior":
        player["observation_ids"] = []
    elif case == "short":
        raw["observations"] = raw["observations"][:99]
    elif case == "slow":
        for f in route["frames"]:
            f["video_ms"] *= 4
    elif case == "stationary":
        for f in route["frames"]:
            f["players"][0]["position"] = [14, 29]
    else:
        for tick in raw["observations"]:
            if case == "duplicate_times":
                tick["video_ms"] = 0
            elif case == "strong":
                tick["detections"][0]["visual_identity_scores"]["a"] = 0.95
            else:
                tick["detections"][0]["center_plot"][1] = float("nan")
    assert not recurrent_sites(raw, route)


def test_different_round_refused():
    raw, route = example()
    route["frames"][-1]["round_uid"] = "other"
    with pytest.raises(ValueError, match="round"):
        recurrent_sites(raw, route)


@pytest.mark.parametrize("nearby", [False, True])
def test_lookback_cannot_reinsert_or_reinforce_mark(monkeypatch, nearby):
    raw, route = example()
    marks = StaticMarks(raw, route)
    raw = dict(observations=[dict(video_ms=0, detections=[])])
    items = raw["observations"][0]["detections"]
    if nearby:
        items.append(dict(center_px=[20, 25], identity_scores={"a": 0.1}))
    before = deepcopy(items)
    monkeypatch.setattr(evidence, "unsupported_times", lambda *_: {0: {"a"}})
    match = dict(
        position=[14, 29],
        center_px=[20, 25],
        similarity=0.99,
        identity_margin=0.5,
        location_margin=0.5,
        exemplar=0,
    )
    bank = dict(
        frames=[dict(video_ms=0, matches={"a": match})], exemplars=[dict(support=[])]
    )
    monkeypatch.setattr(evidence.appearance, "search", lambda *args, **kwargs: bank)
    source = dict(avatar_diameter_px=15)
    evidence.supplement(
        raw, route, source, None, lookback=True, reject_portrait=marks.reject_portrait
    )
    assert items == before
    evidence.supplement(raw, route, source, None, lookback=True)
    assert items[0]["identity_scores"]["a"] == 0.99


def test_mask_preserves_pov_shared_and_other_players():
    raw, route = example()
    dets = [o["detections"][0] for o in raw["observations"]]
    dets[0]["named_pov_evidence"] = {"uid": "a"}
    dets[1]["shared_uids"] = ["a", "b"]
    before = deepcopy(dets[:2])
    marks = StaticMarks(raw, route)
    assert marks.report()["masked_votes"] == len(dets) - 2
    assert dets[:2] == before
    for key in ("identity_scores", "visual_identity_scores"):
        assert dets[2][key] == {"a": 0, "b": 0.02}


def test_a_second_confirmed_mark_cannot_take_over_a_displaced_player():
    raw, route = example()
    for tick in raw["observations"]:
        other = deepcopy(tick["detections"][0])
        other.update(
            center_plot=[75, 65], detection_id="other-" + other["detection_id"]
        )
        other["identity_scores"]["c"] = 0.04
        tick["detections"].append(other)
    for i, frame in enumerate(route["frames"]):
        other = deepcopy(frame["players"][0])
        other.update(
            player_uid="b",
            position=[75, 65] if i % 2 else [55, 40],
            observation_ids=["other-" + str(i * 4)],
        )
        frame["players"].append(other)
    marks = StaticMarks(raw, route)
    assert marks.reject_portrait("a", [75, 65])
    assert not marks.reject_portrait("c", [75, 65])
    assert raw["observations"][0]["detections"][1]["identity_scores"] == {
        "a": 0,
        "b": 0,
        "c": 0.04,
    }


def test_different_media_refused():
    raw, route = example()
    route["provenance"]["upstream"]["media_sha256"] = "another"
    with pytest.raises(ValueError, match="broadcast"):
        StaticMarks(raw, route)
