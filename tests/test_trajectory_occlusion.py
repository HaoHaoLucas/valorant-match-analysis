from copy import deepcopy
import math

import pytest

from src.vod_enrichment.trajectory_occlusion import predict_occluded_positions


def example():
    roster = [{"player_uid": uid, "team_uid": "A"} for uid in ("target", "peer")]
    frames, observations = [], []
    for i in range(15):
        t = 100 * i
        x = 20 + 0.3 * i

        def root(uid, y):
            return dict(
                player_uid=uid,
                life_state="alive",
                life_segment_id="l1",
                position=[x, y],
                method="v2_track_assignment",
                identity_status="assigned",
                position_source="observed",
                observation_ids=[f"{uid}-{i}"],
            )

        peer = root("peer", 35)
        target = root("target", 37)
        if 0 < i < 14:
            target.update(
                position=None,
                position_source=None,
                identity_status="unassigned",
                method="unsupported_identity_prior",
                observation_ids=[],
                break_before=True,
            )
        frames.append(dict(video_ms=t, round_uid="round", view_valid=True, players=[target, peer]))
        observations.append(dict(video_ms=t, view_valid=True, detections=[]))
    return (
        dict(frames=frames),
        dict(roster=roster, observations=observations),
        dict(
            avatar_diameter_px=4,
            registration=dict(rect=[0, 0, 100, 100], homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ),
    )


def test_bracket_and_native_separation_preserve_measurements():
    routes, raw, source = example()
    frames = routes["frames"]
    for i in (6, 7):
        x, y = frames[i]["players"][1]["position"]
        raw["observations"][i]["detections"].append(
            dict(
                center_plot=[x + 1, y],
                detection_id=f"visible-{i}",
                visual_team_uid="A",
                visual_identity_scores={"target": 0.95},
                detector_score=0.93,
            )
        )
    before = deepcopy(frames)
    # The native frame format identifies players by UID.
    frames[5]["players"].reverse()
    assert predict_occluded_positions(routes, raw, source) == 13
    assert frames[0] == before[0] and frames[-1] == before[-1]
    for i in range(1, 14):
        target, peer = sorted(frames[i]["players"], key=lambda p: p["player_uid"], reverse=True)
        assert peer == before[i]["players"][1]
        assert target["position"] != peer["position"]
        assert target["occlusion_anchors"] == "bracketed" and target["identity_status"] == "ambiguous"
        assert {"target-0", "target-14"} <= set(target["support_ids"])
        if i in (6, 7):
            assert target["position"] == [peer["position"][0] + 1, peer["position"][1]]
            assert target["offset_source"] == "native_centers"
    assert predict_occluded_positions(routes, raw, source) == 0


@pytest.mark.parametrize(
    "condition",
    [
        "cut",
        "teleport",
        "dead",
        "life_change",
        "competing_peer",
        "allied",
        "distant_exit",
        "far_identity",
        "tentatively_claimed_far_identity",
    ],
)
def test_conflicting_evidence_does_not_create_a_route(condition):
    routes, raw, source = example()
    frames = routes["frames"]
    peer = frames[7]["players"][1]
    if condition == "cut":
        frames[7]["validity"] = dict(cut=True)
    elif condition == "dead":
        peer["life_state"] = "dead"
    elif condition == "teleport":
        peer["verified_displacement"] = {"kind": "teleport"}
    elif condition == "life_change":
        peer["life_segment_id"] = "second"
    elif condition == "competing_peer":
        raw["roster"].append(dict(player_uid="other", team_uid="A"))
        for f in frames:
            f["players"].append(dict(f["players"][1], player_uid="other"))
    elif condition == "allied":
        raw["minimap_team_uid"] = "A"
    elif condition in ("far_identity", "tentatively_claimed_far_identity"):
        raw["observations"][7]["detections"].append(
            dict(
                center_plot=[80, 10],
                detection_id="other-site",
                visual_team_uid="A",
                visual_identity_scores={"target": 0.98},
                detector_score=0.95,
            )
        )
        if condition == "tentatively_claimed_far_identity":
            raw["roster"].append(dict(player_uid="third", team_uid="A"))
            for i, f in enumerate(frames):
                f["players"].append(
                    dict(
                        peer,
                        player_uid="third",
                        identity_status="ambiguous",
                        position_source="tracked",
                        position=[80, 10],
                        observation_ids=["other-site"] if i == 7 else [],
                    )
                )
    else:
        frames[-1]["players"][0]["position"] = [90, 90]
    before = deepcopy(frames)
    assert predict_occluded_positions(routes, raw, source) == 0
    assert before == frames


def test_one_sided_estimate_requires_and_respects_carrier_evidence():
    routes, raw, source = example()
    frames = routes["frames"]
    frames[0]["players"][0]["life_state"] = "unknown"
    assert predict_occluded_positions(routes, raw, source) == 0
    for i in (1, 2, 7):
        target, peer = frames[i]["players"]
        x, y = peer["position"]
        target["position_region"] = dict(
            video_ms=100 * i,
            center=[x + 1.2, y],
            radius_percent=1.2,
            nearby_teammate={"player_uid": "peer"},
            evidence_ids=["carrier-badge"],
        )
    assert predict_occluded_positions(routes, raw, source) == 13
    for frame in frames[1:-1]:
        p = frame["players"][0]
        assert p["occlusion_anchors"] == "one_sided"
        assert p["position_source"] == "extrapolated"
        if region := p.get("position_region"):
            assert math.dist(p["position"], region["center"]) <= region["radius_percent"] + 1e-6


def test_identical_anchor_centers_have_no_measured_bearing():
    routes, raw, source = example()
    for frame in (routes["frames"][0], routes["frames"][-1]):
        frame["players"][0]["position"] = list(frame["players"][1]["position"])
    assert predict_occluded_positions(routes, raw, source) == 13
    for frame in routes["frames"][1:-1]:
        p, peer = frame["players"]
        assert p["offset_source"] == "display_separation"
        assert 0 < math.dist(p["position"], peer["position"]) < 1


def test_vacated_native_core_excludes_a_proposed_coordinate():
    routes, raw, source = example()
    state = routes["frames"][7]["players"][0]
    state.update(method="vacated_prior_site", rejected_prior_id="target-0")
    raw["observations"][0]["detections"].append(dict(detection_id="target-0", center_px=[20, 37]))
    before = deepcopy(routes)
    assert predict_occluded_positions(routes, raw, source) == 0
    assert routes == before
