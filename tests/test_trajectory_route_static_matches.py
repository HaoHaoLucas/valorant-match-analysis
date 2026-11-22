import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_portrait_controls as controls


@pytest.mark.parametrize(
    "case",
    ["static", "real_portrait", "detector_present", "one_control", "moving_candidate"],
)
def test_stationary_appearance_requires_three_native_negative_controls(
    monkeypatch, case
):
    times = [0, 200, 400, 2000, 3000, 4000]
    frames = []
    obs = []
    matches = []
    pictures = {}
    for t in times:
        x = 22 + (t // 100 if case == "moving_candidate" and t < 1000 else 0)
        state = dict(player_uid="p", life_state="alive", position=None)
        detections = [
            dict(detection_id=str(t) + "a", center_px=[63, 62]),
            dict(detection_id=str(t) + "b", center_px=[75, 50]),
        ]
        if case == "detector_present" and t < 1000:
            detections.append(dict(detection_id="icon", center_px=[x, 23]))
        if t >= 2000 and (case != "one_control" or t == 2000):
            state.update(
                position=[63, 62],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[str(t) + "a"],
            )
        frames.append(dict(video_ms=t, view_valid=True, round_uid="r", players=[state]))
        obs.append(
            dict(video_ms=t, round_uid="r", view_valid=True, detections=detections)
        )
        if t < 1000:
            matches.append(dict(video_ms=t, matches={"p": dict(center_px=[x, 23])}))
        im = np.zeros((90, 90, 3), dtype=np.uint8)
        im[16:30, 15:29] = [24, 20, 80]
        if case == "real_portrait" and t < 1000:
            im[19:27, 19:26] = [180, 205, 190]
        pictures[t] = im
    monkeypatch.setattr(
        controls.visual,
        "_crops_at",
        lambda path, rect, needed: ((t, pictures[t]) for t in sorted(needed)),
    )
    bundle = dict(frames=frames)
    src = dict(
        registration=dict(rect=[0, 0, 90, 90], homography=np.eye(3).tolist()),
        media_path="local",
        avatar_diameter_px=12,
    )
    evidence = dict(frames=matches)
    result, audit = controls.filter_static_matches(bundle, src, evidence, obs)
    if case == "static":
        assert len(audit) == 3 and all(
            len(entry["negative_observations"]) == 3 for entry in audit
        )
        assert all(not row["matches"] for row in result["frames"])
    else:
        assert result is evidence and not audit
    assert all("p" in row["matches"] for row in matches)
    assert frames[times.index(2000)]["players"][0]["position_source"] == "observed"
