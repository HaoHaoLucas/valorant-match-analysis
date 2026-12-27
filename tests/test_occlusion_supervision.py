"""Native-pixel identity supervision tests. No trajectory or classifier output is needed."""
from copy import deepcopy
import hashlib

import numpy as np
import pytest

from src.vod_enrichment.occlusion_supervision import frame_supervision, independent_team_colors
from src.vod_enrichment.trajectory_compact_identity import native_square_crop
from src.vod_enrichment.trajectory_round_team_mapping import build_round_mapping


IMAGE = np.random.default_rng(11).integers(0, 256, size=(56, 80, 3), dtype=np.uint8)
ROSTER = [
    dict(player_uid="a", pid="1", team_uid="A", agent="omen"),
    dict(player_uid="b", pid="2", team_uid="A", agent="kay/o"),
    dict(player_uid="c", pid="3", team_uid="B", agent="omen"),
]


def scene(gap=4):
    players, events = [], []
    for i, (person, x) in enumerate(zip(ROSTER, [15, 15+gap, 62], strict=True)):
        pid = str(i+1)
        pos = dict(x=x*10-100, y=-128.5)
        events.append(dict(type="snapshot", t=1001.25, actorId=i+1, pos=pos))
        players.append(dict(pid=pid, player_uid=person["player_uid"], agent=person["agent"],
                            team=person["team_uid"], x=x, y=20, event_index=i, pos=dict(pos),
                            alive=True, pixels=dict(color_support=True)))
    frame = dict(t=1001.25, target_ms=4.5, pts=0, bracket_ms=[0, 33], strict=True, view_valid=True,
                 team_colors={"A": "teal", "B": "red"}, complete=True, alive=["1", "2", "3"],
                 detections=[dict(id="f", x=15.5, y=20)], players=players)
    return frame, events


def build(frame, events, **kwargs):
    return frame_supervision(frame, events, IMAGE, roster=ROSTER, avatar_diameter_px=12,
                             measurement_id="native", **kwargs)


def votes(frame, hero="kayo", color="teal", index=0):
    d = frame["detections"][index]
    img, _ = native_square_crop(IMAGE, [d["x"], d["y"]], avatar_diameter_px=12, measurement_id="native")
    digest = hashlib.sha256(img.tobytes()).hexdigest()
    return [dict(reader=name, pts=frame["pts"], crop_sha256=digest, detection_id=d["id"],
                 agent=hero, team_color=color, status="readable") for name in ("one", "two")]


def test_nearest_projection_neither_identifies_a_visible_portrait_nor_implies_background():
    frame, events = scene()
    frame["detections"][0].update(score=1, identity_scores={"a": 1.0})
    before = deepcopy(frame)
    result = build(frame, events)
    a, b, c = result["slots"]
    assert frame == before
    assert a["nearby"] == [dict(pid="2", team="A", agent="kay/o", distance_px=4, dx=4, dy=0)]
    assert a["geometry"] == b["geometry"] == "overlap"
    for slot in (a, b):
        assert slot["visibility"] == "unknown" and slot["ignore_reason"] == "needs_visual_review"
        assert slot["identity_target"] is None and slot["identity_weight"] == 0
        assert slot["detection_id"] is None and not slot["negative_supervision"]
    assert c["identity_source"] == "rib_isolated_weak" and c["identity_target"] == "c"
    assert c["visibility"] == "unknown" and c["detection_id"] is None
    assert c["t"] == events[2]["t"] and c["pos"] == events[2]["pos"]
    assert c["pts"] == 0 and c["dt"] == -4.5 and c["timing_uncertainty_ms"] is None


def test_visible_owner_can_be_farther_away_and_review_cannot_change_coordinates():
    frame, events = scene()
    frame["timing_uncertainty_ms"] = 80
    reads = votes(frame)
    reads[0]["agent"] = "KAY/O"
    result = build(frame, events, reviews=reads)
    a, b, _ = result["slots"]
    assert result["reviews"][0]["visual_uid"] == "b"
    assert a["identity_target"] is None and b["identity_target"] == "b"
    assert b["identity_source"] == "review_agreement" and b["visibility"] == "readable"
    assert b["x"] == 19 and b["detection_xy"] == (15.5, 20)
    assert b["crop_sha256"] == reads[0]["crop_sha256"] and b["timing_uncertainty_ms"] == 80
    assert not b["human_confirmed"]


@pytest.mark.parametrize("change,reason", [
    ({"strict": False}, "outside_anchors"),
    ({"bracket_ms": [None, 33]}, "missing_native_bracket"),
    ({"bracket_ms": None}, "missing_native_bracket"),
    ({"pts": None}, "missing_native_bracket"),
    ({"pts": 33}, "invalid_nearest_pts"),
    ({"target_ms": 16.5, "pts": 0}, "invalid_nearest_pts"),
    ({"pts": 4.5}, "invalid_nearest_pts"),
    ({"target_ms": -3}, "invalid_nearest_pts"),
    ({"bracket_ms": [0, 1000], "target_ms": 350}, "native_frame_gap"),
    ({"bracket_ms": [0, 1000], "target_ms": 1}, "native_frame_gap"),
    ({"view_valid": False}, "invalid_view"),
    ({"validity": {"registration_valid": False}}, "invalid_view"),
    ({"cut": True}, "invalid_view"),
    ({"validity": {"broadcast_replay": True}}, "invalid_view"),
    ({"complete": False}, "uncertain_life"),
    ({"excluded_snapshot_pids": ["4"]}, "uncertain_life"),
    ({"unknown_life": ["9"]}, "uncertain_life"),
    ({"alive": ["1", "2"]}, "uncertain_life"),
])
def test_unusable_frame_retains_slots_and_disables_every_identity_target(change, reason):
    frame, events = scene()
    reads = votes(frame)
    frame.update(change)
    result = build(frame, events, reviews=reads)
    assert len(result["slots"]) == 3
    assert all(s["ignore_reason"] == reason and s["identity_target"] is None for s in result["slots"])
    assert result["reviews"][0]["visual_uid"] is None


def test_tie_resolves_to_the_later_frame_and_uses_its_original_pixels():
    frame, events = scene()
    frame.update(target_ms=16.5, pts=33, roi_sha256=hashlib.sha256(IMAGE.tobytes()).hexdigest())
    assert build(frame, events)["slots"][-1]["identity_weight"] == 1
    frame["roi_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="mismatched native ROI"):
        build(frame, events)


@pytest.mark.parametrize("changed", [
    dict(type="ability"), dict(actorId=91), dict(t=1001.26), dict(pos=dict(x=51, y=-128.5)),
])
def test_rejects_interpolation_and_wrong_source(changed):
    frame, events = scene()
    events[0].update(changed)
    with pytest.raises(ValueError, match="original RIB event"):
        build(frame, events)


def test_raw_actor_must_belong_to_the_same_roster_player_as_the_supplied_uid():
    frame, events = scene()
    roster = [dict(person, player_uid=f"11-m1-{i+1}") for i, person in enumerate(ROSTER)]
    for p, role in zip(frame["players"], roster, strict=True):
        p["player_uid"] = role["player_uid"]
        del role["pid"]
    args = dict(roster=roster, avatar_diameter_px=12, measurement_id="native")
    assert frame_supervision(frame, events, IMAGE, **args)["slots"][2]["identity_target"] == "11-m1-3"
    events[2]["actorId"] = 4
    frame["players"][2]["pid"] = "4"
    frame["alive"][2] = "4"
    with pytest.raises(ValueError, match="roster"):
        frame_supervision(frame, events, IMAGE, **args)
    roster[2]["pid"] = "4"
    with pytest.raises(ValueError, match="conflicting roster"):
        frame_supervision(frame, events, IMAGE, **args)


def test_extra_and_conflicting_snapshots_never_create_new_identity_targets():
    frame, events = scene()
    repeated = events + [deepcopy(events[0])]
    assert build(frame, repeated) == build(frame, events)
    for extra in [dict(events[0], actorId=9), dict(events[0], pos={"x": 20, "y": 2})]:
        result = build(frame, events+[extra], reviews=votes(frame))
        assert len(result["slots"]) == 3 and not result["reviews"][0]["visual_uid"]
        assert all(s["ignore_reason"] == "snapshot_set_conflict" for s in result["slots"])
    frame["excluded_snapshot_pids"] = ["9"]
    dead = dict(events[0], actorId=9)
    assert all(s["ignore_reason"] == "uncertain_life" for s in build(frame, events+[dead])["slots"])


def test_isolation_requires_colour_and_unique_native_detection_for_detection_label():
    frame, events = scene(gap=18)
    a = build(frame, events)["slots"][0]
    assert a["geometry"] == "isolated" and a["detection_id"] == "f"
    frame["detections"].append(dict(id="g", x=19.5, y=20))
    a = build(frame, events)["slots"][0]
    assert a["identity_source"] == "rib_isolated_weak" and a["detection_id"] is None
    frame["team_colors"] = {}
    assert all(not s["identity_weight"] for s in build(frame, events)["slots"])


@pytest.mark.parametrize("choice", [dict(agent="omen"), dict(team_color="red"), dict(status="unknown")])
def test_disagreement_and_abstention_cannot_fall_back_to_a_weak_label(choice):
    frame, events = scene(gap=22)
    reads = votes(frame)
    reads[1].update(choice)
    result = build(frame, events, reviews=reads)
    assert result["reviews"][0]["ignore_reason"] == "unresolved_read"
    assert not result["slots"][0]["identity_weight"]
    assert not build(frame, events, reviews=reads[:1])["slots"][0]["identity_weight"]


def test_reference_to_wrong_pixels_time_or_duplicate_reader_is_rejected():
    frame, events = scene()
    for changed in (dict(pts=33), dict(crop_sha256="stale"), dict(reader="two"), dict(detection_id="other")):
        reads = votes(frame)
        reads[0].update(changed)
        with pytest.raises(ValueError):
            build(frame, events, reviews=reads)


def test_agreement_is_separate_from_geometry_and_team_constraints():
    frame, events = scene()
    before = build(frame, events)
    after = build(frame, events, reviews=votes(frame, hero="omen", color="red"))
    r = after["reviews"][0]
    assert r["visual_uid"] == "c" and r["ignore_reason"] == "outside_avatar_radius"
    assert after["slots"][2] == before["slots"][2]
    assert after["slots"][2]["identity_source"] == "rib_isolated_weak"
    frame["team_colors"] = {"A": "red", "B": "red"}
    r = build(frame, events, reviews=votes(frame, hero="omen", color="red"))["reviews"][0]
    assert r["visual_uid"] is None and r["ignore_reason"] == "no_unique_team_agent"


@pytest.mark.parametrize("same_pixels", [False, True])
def test_duplicate_claims_fail_closed_without_greedy_ordering(same_pixels):
    frame, events = scene()
    frame["detections"].append(dict(id="f2", x=15.5 if same_pixels else 18, y=20))
    reads = votes(frame) + votes(frame, hero="omen" if same_pixels else "kayo", index=1)
    for order in (reads, reads[::-1]):
        output = build(frame, events, reviews=order)
        assert all(r["ignore_reason"] == "competing_detections" for r in output["reviews"])
        assert all(not p["identity_weight"] for p in output["slots"][:2])


def test_duplicate_pixels_cannot_discard_an_abstaining_reader():
    frame, events = scene()
    frame["detections"].append(dict(id="alias", x=15.5, y=20))
    reads = votes(frame) + votes(frame, hero="omen", index=1)
    reads[-1]["status"] = "unknown"
    for order in (reads, reads[::-1]):
        result = build(frame, events, reviews=order)
        assert all(r["ignore_reason"] for r in result["reviews"])
        assert all(not p["identity_weight"] for p in result["slots"][:2])


def test_named_hud_bindings_can_use_the_same_segment_without_using_avatar_predictions():
    obs = [dict(round_uid="r", video_ms=t, view_valid=True) for t in (0, 33)]
    names = {c: dict(team_uid=uid, start_ms=33,
                     evidence=[dict(identity_verified=True, slot_index=i) for i in slots])
             for c, uid, slots in (("red", "B", (5, 6)), ("teal", "A", (0, 1)))}
    report = build_round_mapping(obs, {33: dict(team_bindings=names)}, ROSTER)
    assert independent_team_colors(obs[0], report) == ({"A": "teal", "B": "red"}, "offline_round_named_hud")
    for change in (dict(round_uid="other"), dict(cut=True), dict(broadcast_replay=True), dict(video_ms=34)):
        assert independent_team_colors(dict(obs[0], **change), report) == ({}, None)
    assert independent_team_colors(obs[0], dict(report, reference_labels_read=True)) == ({}, None)
    interval = report["intervals"][0]
    interval.update(status="continued_single_side", witnessed_from_ms=33)
    for item in interval["mapping"].values():
        item["method"] = "single_side_named_hud_continuation"
    assert independent_team_colors(obs[0], report) == ({}, None)
    assert independent_team_colors(obs[1], report)[0] == {"A": "teal", "B": "red"}
    interval.update(status="visual_consensus")
    for item in interval["mapping"].values():
        item["method"] = "unique_portraits"
    assert independent_team_colors(obs[1], report) == ({}, None)
