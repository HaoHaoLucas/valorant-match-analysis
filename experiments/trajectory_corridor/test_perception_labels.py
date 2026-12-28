from copy import deepcopy
import hashlib

import numpy as np
import pytest

from .perception_labels import label_frame


def example():
    image = np.full((100, 100, 3), 64, dtype=np.uint8)
    replay = dict(map="test", bounds={"min": dict(x=0, y=0), "max": dict(x=100, y=100)})
    roster, events, players = [], [], []
    for i, (x, team, agent) in enumerate([(30, "a", "omen"), (34, "a", "cypher"), (80, "b", "cypher")]):
        pid = str(i + 1)
        uid = f"45-m1-{pid}"
        roster.append(dict(player_uid=uid, team_uid=team, agent=agent))
        pos = dict(x=x, y=50)
        events.append(dict(type="snapshot", t=500.0, actorId=pid, pos=dict(pos)))
        players.append(dict(pid=pid, player_uid=uid, x=x, y=50, pos=pos, event_index=i, alive=True,
                            team=team, agent=agent, same_life=True, pixels={"color_support": True}))
    source = dict(registration=dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist()),
                  avatar_diameter_px=12, measurement_id="measured", roster=roster)
    frame = dict(t=500, target_ms=105, pts=100, bracket_ms=[100, 133], pts_ticks=9000,
                 bracket_ticks=[9000, 11970], strict=True, complete=True, view_valid=True,
                 has_observation=True, alive=["1", "2", "3"], players=players,
                 roi_sha256=hashlib.sha256(image).hexdigest(), team_colors={"a": "teal", "b": "red"},
                 detections=[dict(id="d", x=30, y=50)])
    return dict(frame=frame, events=events, image_bgr=image, replay=replay, source=source, time_base=(1, 90000))


def consensus(**changes):
    note = dict(detection_id="d", pts=100, crop_sha256=hashlib.sha256(bytes([64]) * (14 * 14 * 3)).hexdigest(),
                readability="readable", visibility="partial")
    return {**note, **changes}


def votes():
    return [dict(**consensus(), reader=reader, agent="cypher", team_color="teal", status="readable")
            for reader in ("a", "b")]


def test_position_support_includes_both_people_and_nearest_never_overrides_visual_evidence():
    scene = example()
    before = deepcopy(scene["frame"])
    result = label_frame(**scene, appearance=[consensus()], reviews=votes())
    assert scene["frame"] == before
    assert len(result["positions"]) == 3
    d, = result["detections"]
    assert d["native_size_px"] == [14, 14]
    assert [p["player_uid"] for p in d["position_candidates"]] == ["45-m1-1", "45-m1-2"]
    assert d["visual_owner"] == d["identity_target"] == "45-m1-2"
    assert (d["visibility"], d["readability"], d["agent"]) == ("partial", "readable", "cypher")
    assert not d["negative_supervision"]
    ambiguous, = label_frame(**scene)["detections"]
    assert ambiguous["identity_weight"] == 0 and ambiguous["visual_owner"] is None


@pytest.mark.parametrize("status", ["severe", "partial", "no_portrait"])
def test_unknown_and_unreadable_preserve_position_and_mask_identity(status):
    scene = example()
    review = consensus(visibility=status, readability="unreadable")
    result = label_frame(**scene, appearance=[review], reviews=votes())
    assert len(result["positions"]) == 3
    d, = result["detections"]
    assert d["identity_target"] is None and d["agent"] is None
    assert d["identity_weight"] == 0 and not d["negative_supervision"] and d["visual_owner"] is None
    scene["frame"].update(has_observation=False, detections=[])
    unobserved = label_frame(**scene)
    assert unobserved["positions"] == result["positions"] and not unobserved["sampled"]
    assert unobserved["detections"] == []


def test_life_confirmation_required_for_owner_but_never_drops_coordinates():
    scene = example()
    del scene["frame"]["players"][1]["same_life"]
    out = label_frame(**scene, reviews=votes())
    assert not out["positions"][1]["same_life"] and out["positions"][1]["xy"] == [34, 50]
    assert not out["detections"][0]["identity_weight"]


def test_isolated_weak_not_accepted_as_owner_or_readability():
    scene = example()
    scene["frame"]["detections"][0]["x"] = 80
    weak, = label_frame(**scene)["detections"]
    assert weak["identity_source"] == "rib_isolated_weak"
    assert weak["visual_owner"] is None and weak["readability"] is None
    masked, = label_frame(**scene, appearance=[consensus()])["detections"]
    assert not masked["identity_weight"] and masked["visual_owner"] is None


@pytest.mark.parametrize("change", [
    {"target_ms": 123}, {"strict": False}, {"pts_ticks": 9010}, {"bracket_ticks": [9000, 11971]},
    {"cut": True}, {"complete": False}, {"roi_sha256": "altered"}, {"has_observation": False},
])
def test_wrong_clock_or_invalid_image_rejected(change):
    scene = example()
    scene["frame"].update(change)
    with pytest.raises(ValueError):
        label_frame(**scene)


@pytest.mark.parametrize("change", [
    {"pts": 101}, {"crop_sha256": "altered"}, {"detection_id": "unrelated"},
    {"visibility": "no_portrait"}, {"visibility": "imputed"},
])
def test_stale_or_invalid_appearance_rejected(change):
    with pytest.raises(ValueError):
        label_frame(**example(), appearance=[consensus(**change)])


def test_original_events_required_and_projection_cannot_move():
    scene = example()
    scene["frame"]["players"][0]["x"] = 30.5
    with pytest.raises(ValueError, match="Projection"):
        label_frame(**scene)
    scene["frame"]["players"][0]["pos"]["x"] = 30.5
    with pytest.raises(ValueError, match="original RIB"):
        label_frame(**scene)
    scene = example()
    scene["events"].append(dict(scene["events"][0], actorId="new"))
    with pytest.raises(ValueError, match="original events"):
        label_frame(**scene)
