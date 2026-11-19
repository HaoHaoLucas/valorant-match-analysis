import json

import numpy as np
import pytest
from src.vod_enrichment import trajectory_route_center_recheck as recheck


def test_isolation_preserves_native_scale_and_background():
    roi = np.zeros((40, 60, 3), dtype=np.uint8)
    roi[16:24, 26:34] = 211

    def detector(canvas):
        assert canvas.shape == roi.shape
        assert np.all(canvas[16:24, 26:34] == 211)
        assert (canvas[15, 25] == [112, 117, 117]).all()
        return [dict(box=[26, 16, 34, 24], score=0.75)]

    result = recheck.isolate(roi, (30, 20), 8, 1, detector)
    assert result == dict(
        geometry="confirmed", recheck_px=[30, 20], detector_score=0.75, delta_px=0
    )
    assert recheck.isolate(roi, (0, 0), 8, 1, detector)["geometry"] == "clipped"
    for boxes, verdict in [
        ([], "no_center"),
        ([[32, 18, 34, 22]], "off_center"),
        ([[28, 18, 30, 22], [30, 18, 32, 22]], "multiple_centers"),
    ]:
        result = recheck.isolate(
            roi, (30, 20), 8, 1, lambda _: [dict(box=b, score=0.9) for b in boxes]
        )
        assert result["geometry"] == verdict


def state(uid, i):
    direct = i in (0, 4)
    return dict(
        player_uid=uid,
        position=[30, 20],
        life_state="alive",
        identity_status="assigned",
        position_source="observed" if direct else "interpolated",
        method="baseline",
        observation_ids=[f"{uid}-{i}"] if direct else [],
    )


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "missing_root",
        "overlap",
        "cut",
        "other_life",
        "unreachable",
        "shared",
        "human",
        "camera",
        "another_round",
        "replace_offset",
        "retain_confirmed",
        "two_candidates",
    ],
)
def test_geometry_needs_unique_continuous_named_support(tmp_path, monkeypatch, case):
    frames = [
        dict(
            video_ms=i * 100,
            round_uid="round",
            view_valid=True,
            players=[state("a", i)],
        )
        for i in range(5)
    ]
    player = frames[2]["players"][0]
    if case == "missing_root":
        frames[-1]["players"][0]["observation_ids"] = []
    elif case == "overlap":
        for i, f in enumerate(frames):
            f["players"].append(state("b", i))
    elif case == "cut":
        frames[1]["validity"] = {"cut": True}
    elif case == "another_round":
        frames[4]["round_uid"] = "other"
    elif case == "camera":
        player["camera_gap_estimate"] = {"position": [30, 20]}
    elif case == "other_life":
        frames[4]["players"][0]["life_segment_id"] = "next"
    elif case == "unreachable":
        frames[1]["players"][0]["position"] = [20, 10]
    elif case == "shared":
        player["group_id"] = "multiple"
    elif case == "human":
        player["provenance"] = {"human_confirmed": True}
    spec = tmp_path / "models.json"
    spec.write_text(json.dumps({"detector": {"model_sha256": "test", "weights": "centers.pt"}}))
    source = dict(
        media_path="video",
        avatar_diameter_px=8,
        crop_margin=1,
        registration={"rect": [0, 0, 60, 40], "homography": np.eye(3).tolist()},
    )
    obs = [
        dict(
            video_ms=200,
            round_uid="round",
            view_valid=True,
            detections=[
                dict(detection_id="candidate", center_px=[30, 20], center_plot=[30, 20])
            ],
        )
    ]
    detections = obs[0]["detections"]
    if case in {"replace_offset", "retain_confirmed"}:
        old_x = 35 if case == "replace_offset" else 31
        detections.append(
            dict(detection_id="old", center_px=[old_x, 20], center_plot=[old_x, 20])
        )
        player.update(
            position_source="observed", position=[old_x, 20], observation_ids=["old"]
        )
    if case == "two_candidates":
        detections.append(
            dict(detection_id="competitor", center_px=[31, 20], center_plot=[31, 20])
        )
    def load_detector(detector):
        assert detector["weights"] == spec.parent / "centers.pt"

    monkeypatch.setattr(recheck, "_load_detector", load_detector)
    monkeypatch.setattr(
        recheck, "_detect", lambda *_: [dict(box=[26, 16, 34, 24], score=0.9)]
    )
    monkeypatch.setattr(
        recheck.visual,
        "_crops_at",
        lambda *_: [(200, np.zeros((40, 60, 3), dtype=np.uint8))],
    )
    report = recheck.refine({"frames": frames}, source, obs, None, spec)
    assert report["counts"].get("confirmed") == (
        2 if case in {"retain_confirmed", "two_candidates"} else 1
    )
    if case in {"ok", "replace_offset"}:
        assert player["observation_ids"] == ["candidate"]
        assert [s["observation_ids"] for s in player["support"]] == [
            ["candidate"],
            ["a-0"],
            ["a-4"],
        ]
        assert report["rows"][0]["assigned_uid"] == "a"
        if case == "replace_offset":
            assert report["rows"][0]["previous_detection_ids"] == ["old"]
            assert report["counts"]["no_center"] == 1
    else:
        assert report["assigned"] == 0 and player["method"] == "baseline"
