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


@pytest.mark.parametrize("case", ["flash", "new_portrait", "no_fixed_site"])
def test_flash_uses_surrounding_pixels_and_an_independently_proven_site(
    monkeypatch, case
):
    normal = [] if case == "no_fixed_site" else [0, 200, 400]
    flashed = [1600, 1800, 2000]
    negative = [5000, 6000, 7000]
    pictures = {}
    frames = []
    observations = []
    matches = []
    rng = np.random.default_rng(9)
    base = rng.integers(20, 150, (90, 90, 3), dtype=np.uint8)
    for t in normal + flashed + negative:
        im = base.copy()
        p = dict(player_uid="p", position=None, life_state="alive")
        if t in flashed:
            im = np.rint(0.55 * im + 75).astype(np.uint8)
            if case == "new_portrait":
                im[20:27, 20:27] = [40, 140, 225]
        if t in negative:
            p.update(
                position=[65, 65],
                position_source="observed",
                identity_status="assigned",
                observation_ids=["other"],
            )
        else:
            matches.append(dict(video_ms=t, matches={"p": dict(center_px=[23, 23])}))
        pictures[t] = im
        frames.append(dict(video_ms=t, view_valid=True, round_uid="r", players=[p]))
        observations.append(
            dict(
                video_ms=t,
                view_valid=True,
                detections=[
                    dict(detection_id="other", center_px=[65, 65]),
                    dict(detection_id="far", center_px=[76, 50]),
                ],
            )
        )
    monkeypatch.setattr(
        controls.visual,
        "_crops_at",
        lambda path, rect, needed: ((t, pictures[t]) for t in sorted(needed)),
    )
    src = dict(
        media_path="local",
        avatar_diameter_px=12,
        registration=dict(rect=[0, 0, 90, 90], homography=np.eye(3).tolist()),
    )
    _, records = controls.filter_static_matches(
        dict(frames=frames), src, dict(frames=matches), observations
    )
    assert [r["video_ms"] for r in records if "stationary_reading_ms" in r] == (
        flashed if case == "flash" else []
    )
