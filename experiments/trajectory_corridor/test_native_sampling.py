"""Paired sampling uses only the locked control and real supplemental frames."""

from copy import deepcopy
from hashlib import sha256

import pytest

from src.vod_enrichment import trajectory_upstream as upstream

from .native_sampling import replay, schedule


PTS = [0, 30, 67, 104, 135, 165, 208, 242, 269]
BASE = [0, 67, 135, 208, 269]
RID = "7-m2-r003"
RECT = [0, 0, 100, 100]


def _row(t, *, segment=1, valid=True):
    return dict(
        video_ms=t,
        round_uid=RID,
        roi_px=RECT.copy(),
        view_valid=valid,
        segment_id=segment,
        detections=[],
        cut=False,
    )


def _det(t, i, x, scores):
    return dict(
        detection_id=f"{RID}:{t:.6f}:{i}",
        detector_score=0.9,
        center_px=[x, 50],
        center_plot=[x, 50],
        visual_identity_scores=scores,
    )


@pytest.fixture
def round_data():
    roster = [
        dict(player_uid="p", team_uid="A", agent="omen"),
        dict(player_uid="q", team_uid="B", agent="viper"),
    ]
    mapping = dict(round_uid=RID, intervals=[])
    frames = [
        dict(
            video_ms=t,
            round_uid=RID,
            view_valid=True,
            validity={"cut": False},
            players=[
                dict(
                    player_uid=p["player_uid"], life_state="alive", life_segment_id="L"
                )
                for p in roster
            ],
        )
        for t in PTS
    ]
    control = dict(
        frames=frames,
        map_uid="7-m2",
        roster=roster,
        hud_mapping=deepcopy(mapping),
        provenance=dict(
            media_sha256="video",
            matched_replay_positions_used=False,
            center_sha256="center",
            agent_sha256="portrait",
            color_sha256="color",
            upstream=dict(
                method="visual_evidence",
                fps=15,
                old_positions_used=False,
                mapping_sha256=sha256(upstream._encoded(mapping)).hexdigest(),
            ),
        ),
        observations=[_row(t) for t in BASE],
    )
    source = dict(
        roster=roster,
        avatar_diameter_px=12,
        map_id="7-m2",
        media_sha256="video",
        registration=dict(
            rect=RECT.copy(), homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        ),
    )
    models = dict(
        detector=dict(model_sha256="center"),
        checkpoint_sha256="portrait",
        team_color_checkpoint_sha256="color",
    )
    return control, source, mapping, models


def _measured(t):
    row = _row(t)
    det = _det(t, 0, 50, {})
    det.pop("visual_identity_scores")
    det.update(
        portrait=dict(
            checkpoint_sha256="portrait",
            identity_probabilities=dict(omen=0.99, viper=0.01),
            readability_probability=0.98,
        ),
        team_color=dict(
            checkpoint_sha256="color",
            color="teal",
            probabilities=dict(red=0.01, teal=0.99),
        ),
        geometry=dict(avatar_diameter_px=12, geometry_eligible=True),
        isolation_weight=0.9,
        quality_weight=0.9,
        post_nms=[43, 43, 57, 57, 0.9, 0],
    )
    row["detections"].append(det)
    return row


def test_only_original_votes_can_trigger_and_cadence_does_not_drift(round_data):
    control, source, *_ = round_data
    control["observations"][1]["detections"] = [
        _det(67, 0, 10, {"p": 0.95}),
        _det(67, 1, 18, {"q": 0.98}),
    ]
    control["observations"][3]["detections"] = [
        _det(208, 0, 40, {"q": 0.9}),
        _det(208, 1, 75, {"q": 0.87}),
    ]
    before = deepcopy(control)
    result = schedule(control, source, context_ms=40)
    assert control == before
    assert result["A"] == BASE and result["B"] == PTS
    assert result["C"] == sorted(BASE + [30, 104])
    assert result["D"] == sorted(BASE + [242])
    assert result["triggers"][1]["identity"] == ["duplicate_vote"]
    control["frames"][1]["players"][0]["position"] = [99, 99]
    assert schedule(control, source, context_ms=40) == result


def test_changed_identity_requires_a_unique_nearby_center_and_absolute_mass(round_data):
    control, source, *_ = round_data
    for obs, x, scores in zip(
        control["observations"],
        (20, 26, 40, 41, 41),
        ({"p": 0.95}, {"q": 0.6}, {"p": 0.95}, {"q": 0.01}, {"q": 0.4, "p": 0.4}),
        strict=True,
    ):
        obs["detections"] = [_det(obs["video_ms"], 0, x, scores)]
    signals = schedule(control, source, context_ms=40)
    assert [(s["video_ms"], s["identity"]) for s in signals["triggers"]] == [
        (67, ["changed_vote"]),
        (269, ["split_vote"]),
    ]
    assert signals["D"] == sorted(BASE + [30, 104, 242])
    assert signals["C"] == BASE
    control["observations"][0]["detections"].append(_det(0, 1, 32, {"q": 0.95}))
    assert schedule(control, source)["triggers"][0]["video_ms"] == 269


@pytest.mark.parametrize("boundary", ["life", "death", "cut", "replay"])
def test_unsampled_boundaries_clip_both_policies(round_data, boundary):
    control, source, *_ = round_data
    control["observations"][2]["detections"] = [
        _det(135, 0, 10, {"p": 0.8}),
        _det(135, 1, 18, {"p": 0.7}),
    ]
    frame = control["frames"][5]
    if boundary in ("life", "death"):
        for f in control["frames"][5:]:
            if boundary == "life":
                f["players"][0]["life_segment_id"] = "R"
            else:
                f["players"][0]["life_state"] = "dead"
    else:
        frame["validity"]["cut" if boundary == "cut" else "broadcast_replay"] = True
    for obs in control["observations"][3:]:
        obs["segment_id"] = 2 if boundary in ("life", "death") else 3
    plan = schedule(control, source)
    assert plan["C"] == plan["D"] == sorted(BASE + [30, 104])
    assert plan["B"] == PTS


def test_binding_replays_probabilities_and_does_not_alias_either_input(round_data):
    control, source, mapping, models = round_data
    measured = [_measured(30), _row(104), _row(165), _row(242)]
    before = deepcopy((round_data, measured))
    result = replay(*round_data, measured, "B")
    assert (round_data, measured) == before
    assert [o["video_ms"] for o in result["observations"]] == PTS
    assert [o for o in result["observations"] if o["video_ms"] in BASE] == control[
        "observations"
    ]
    player = result["frames"][1]["players"][0]
    assert player["position"] == [50, 50]
    assert player["observation_ids"] == [f"{RID}:30.000000:0"]
    assert result["provenance"]["upstream"]["sampling"]["extra_valid"] == 4
    result["frames"][1]["validity"]["cut"] = True
    player["position"][0] = -1
    assert (round_data, measured) == before
    assert replay(*round_data, [], "A") == control
    for arm in ("C", "D"):
        # The hidden positive portrait cannot select itself.
        assert (
            replay(*round_data, measured, arm)["observations"]
            == control["observations"]
        )


def test_invalid_view_is_recorded_without_a_model_call(round_data):
    control, *_ = round_data
    control["frames"][7]["view_valid"] = False
    control["observations"][-1]["segment_id"] = 3
    measured = [_row(t) for t in (30, 104, 165)]
    observed = replay(*round_data, measured, "B")["observations"][7]
    assert observed == _row(242, segment=2, valid=False)


@pytest.mark.parametrize(
    "bad", ["duplicate", "no_row", "late", "model", "mapping", "box", "segment"]
)
def test_replay_rejects_wrong_or_incomplete_supplement(round_data, bad):
    measured = [_measured(30), _row(104), _row(165), _row(242)]
    if bad == "duplicate":
        measured.append(measured[0])
    elif bad == "no_row":
        measured.pop()
    elif bad == "late":
        measured[-1]["video_ms"] += 0.0001
    elif bad == "model":
        measured[0]["detections"][0]["portrait"]["checkpoint_sha256"] = "other"
    elif bad == "mapping":
        round_data[2]["round_uid"] = "different"
    elif bad == "box":
        measured[0]["detections"][0]["center_plot"][0] += 0.1
    elif bad == "segment":
        measured[0]["segment_id"] += 1
    with pytest.raises(ValueError):
        replay(*round_data, measured, "B")


@pytest.mark.parametrize(
    "bad", ["sealed", "derived", "cadence", "label", "nan", "old_position"]
)
def test_rejects_repaired_or_unsafe_control(round_data, bad):
    control, source, *_ = round_data
    if bad == "sealed":
        control["killfeed_evidence"] = {"status": "scanned"}
    elif bad == "derived":
        control["observations"][0]["detections"] = [
            dict(detection_id="last-portrait:q")
        ]
    elif bad == "cadence":
        control["observations"].pop()
    elif bad == "label":
        control["provenance"]["matched_replay_positions_used"] = True
    elif bad == "nan":
        control["observations"][0]["detections"] = [_det(0, 0, 35, {"q": float("nan")})]
    elif bad == "old_position":
        control["provenance"]["upstream"]["old_positions_used"] = True
    with pytest.raises(ValueError):
        schedule(control, source)
