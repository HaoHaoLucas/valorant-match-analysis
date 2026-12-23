"""Detector evidence and original life timelines bound all four reviews."""

import pytest

from . import occluded_return, opening_bootstrap, prior_reentry, split_interpolation
from .test_occluded_return import scene
from .test_opening_bootstrap import capture as opening
from .test_prior_reentry import capture as prior
from .test_split_interpolation import recording


@pytest.mark.parametrize(
    ("rule", "fixture", "i"),
    [
        (occluded_return, scene, 20),
        (opening_bootstrap, opening, 14),
        (prior_reentry, prior, 16),
        (split_interpolation, recording, 32),
    ],
)
@pytest.mark.parametrize("fault", ["named", "cut", "replay", "life", "guide_life"])
def test_detector_and_raw_life_veto(rule, fixture, i, fault):
    raw, route, source = fixture()
    assert rule.proposals(raw, route, source)
    tick = raw["observations"][i]
    if fault == "named":
        uid = raw["roster"][0]["player_uid"]
        tick["pov_nameplate"] = {"player_uid": uid}
        tick["detections"].append(
            dict(
                detection_id="named",
                named_pov_evidence={"player_uid": uid},
                center_plot=[80, 70],
                visual_identity_scores={uid: 0},
                detector_score=1,
            )
        )
    elif fault == "cut":
        tick["cut"] = True
        if rule is occluded_return:
            route["frames"][i]["players"][1]["observation_ids"] = []
    elif fault == "replay":
        tick["validity"] = {"broadcast_replay": True}
    else:
        for n, frame in enumerate(raw["frames"]):
            frame["players"][int(fault == "guide_life")]["life_segment_id"] = 1 + int(
                n >= i
            )
    assert not rule.proposals(raw, route, source)


@pytest.mark.parametrize("duplicate", [False, True])
def test_prior_requires_full_native_roster(duplicate):
    raw, route, source = prior()
    players = raw["frames"][17]["players"]
    if duplicate:
        players.append(players[1].copy())
    else:
        players.pop()
    assert not prior_reentry.proposals(raw, route, source)
