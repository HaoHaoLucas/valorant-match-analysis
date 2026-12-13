"""Synthetic examples for the standalone visual evidence provider."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_portrait_marks import (
    assess_marks,
    classify_mark,
    make_bank,
    plan_marks,
    probe_marks,
)


def _textures():
    sy, sx = np.mgrid[-20:21, -20:21]
    rr = np.hypot(sy, sx)
    y = np.random.default_rng(17).integers(40, 130, (41, 41), dtype="uint8")
    portrait = np.repeat(y[..., None], 3, axis=2)
    background = np.full((41, 41, 3), 80, np.uint8)
    background[(sx + sy) % 8 < 3] = 43
    disc = np.full_like(background, 75)
    disc[rr < 6] = (20, 25, 125)
    return portrait, background, disc


def _data():
    portrait, background, disc = _textures()
    roster = [dict(player_uid="person", team_uid="a", agent="avatar")]
    times = [0, 450, 900, 1000, 1067, 1134]
    frames, observations, crops = [], [], {}
    for i, t in enumerate(times):
        oid = f"d{i}"
        high = i < 3
        crops[oid] = portrait.copy() if high else background.copy()
        frames.append(
            dict(
                video_ms=t,
                round_uid="r",
                view_valid=True,
                players=[
                    dict(
                        player_uid="person",
                        life_state="alive",
                        position_source="tracked",
                        observation_ids=[oid],
                    )
                ],
            )
        )
        observations.append(
            dict(
                video_ms=t,
                round_uid="r",
                view_valid=True,
                detections=[
                    dict(
                        detection_id=oid,
                        center_px=[20 + i, 20],
                        detector_score=0.95 if high else 0.5,
                        visual_identity_scores={"person": 0.98 if high else 0.35},
                        visual_team_uid="a",
                    )
                ],
            )
        )
    raw = dict(
        asset_id="a",
        map_uid="map",
        avatar_diameter_px=18,
        roster=roster,
        frames=frames,
        observations=observations,
        provenance={"media_sha256": "bound"},
    )
    route = dict(
        asset_id="a",
        map_uid="map",
        roster=roster,
        frames=deepcopy(frames),
        provenance={"upstream": {"media_sha256": "bound"}},
    )
    source = dict(
        media_sha256="bound",
        avatar_diameter_px=18,
        map_id="map",
        registration={"rect": [20, 20, 200, 200]},
    )
    return raw, route, source, crops


def test_selector_requests_only_candidates_and_separated_references():
    raw, route, source, crops = _data()
    before = deepcopy((raw, route))
    plan = plan_marks(raw, route, source=source, wanted=["d3", "d4", "d5"])
    assert [f["video_ms"] for f in plan["requests"]] == [0, 450, 900, 1000, 1067, 1134]
    assert plan["references"] == {"person": ["d0", "d1", "d2"]}
    assert plan_marks(raw, route, source=source, wanted=[])["requests"] == []
    (group,) = assess_marks(plan, crops)["groups"]
    assert group["detection_ids"] == ["d3", "d4", "d5"]
    assert group["kind"] == "low_chroma_background"
    assert (raw, route) == before


@pytest.mark.parametrize(
    "mode", ["missing_crop", "short_run", "no_refs", "real_overlap", "quiet_marker"]
)
def test_controls_or_a_short_window_abstain(mode):
    raw, route, source, crops = _data()
    if mode == "missing_crop":
        del crops["d4"]
    if mode == "short_run":
        del crops["d5"]
    if mode == "no_refs":
        del crops["d0"]
    if mode == "real_overlap":
        crops["d4"] = np.roll(crops["d1"], 1, axis=1)
    if mode == "quiet_marker":
        crops["d4"] = _textures()[2]
    assert not probe_marks(raw, route, source=source, crops=crops)["groups"]


@pytest.mark.parametrize(
    "mode",
    [
        "scope",
        "wrong_map",
        "wrong_media",
        "unaligned",
        "cut",
        "replay",
        "pause",
        "clock_gap",
        "dead",
        "new_life",
        "portal",
        "pov",
        "shared",
        "casualty",
        "suppressed",
        "wrong_roi",
        "jump",
    ],
)
def test_visual_evidence_cannot_cross_barriers(mode):
    raw, route, source, crops = _data()
    frame = route["frames"][4]
    player = frame["players"][0]
    obs = raw["observations"][4]
    det = obs["detections"][0]
    if mode == "scope":
        raw["minimap_team_uid"] = "a"
    elif mode == "wrong_map":
        source["map_id"] = "other"
    elif mode == "wrong_media":
        source["media_sha256"] = "other"
    elif mode == "unaligned":
        frame["video_ms"] += 0.1
    elif mode in ("cut", "replay", "pause", "clock_gap"):
        frame["validity"] = (
            {"cut": True}
            if mode == "cut"
            else {"clock_span_kind": "missing" if mode == "clock_gap" else mode}
        )
    elif mode == "dead":
        player["life_state"] = "dead"
    elif mode == "new_life":
        player["life_segment_id"] = "next"
    elif mode == "portal":
        player["verified_displacement"] = {"kind": "portal"}
    elif mode == "pov":
        det["named_pov_evidence"] = {"player_uid": "person"}
    elif mode == "shared":
        det["shared_uids"] = ["person", "peer"]
    elif mode == "casualty":
        det["casualty_evidence"] = {"player_uid": "person"}
    elif mode == "suppressed":
        det["suppressed_uids"] = ["person"]
    elif mode == "wrong_roi":
        obs["roi_px"] = [19, 20, 200, 200]
    elif mode == "jump":
        det["center_px"] = [105, 105]
    assert not probe_marks(raw, route, source=source, crops=crops)["groups"]


def test_spatial_ncc_rescues_a_faint_shifted_face_and_disc_is_a_separate_class():
    portrait, background, disc = _textures()
    bank = make_bank([(str(i), portrait) for i in range(3)])
    aligned = classify_mark(np.roll(portrait, 2, axis=0), bank)
    assert aligned["best_ncc"] > 0.99 and not aligned["counterevidence"]
    assert classify_mark(background, bank)["kind"] == "low_chroma_background"
    assert classify_mark(disc, bank)["kind"] == "inner_color_disc"
    assert classify_mark(disc, None) is None
    assert classify_mark(disc[:12, :12], bank) is None
    assert make_bank([("same", portrait)] * 8) is None
    assert make_bank([(str(i), np.zeros_like(portrait)) for i in range(4)]) is None
