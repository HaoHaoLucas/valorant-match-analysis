from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_v2_vacated as vacated


@pytest.mark.parametrize("future_anchor", [False, True])
@pytest.mark.parametrize("condition,removed", [
    ("clear", 5), ("straight_wall", 5), ("stationary", 0), ("overlap", 0),
    ("gray_overlay", 0), ("local_gray_overlay", 0), ("colored_overlay", 0), ("transient_overlay", 0), ("cut", 0),
    ("allied", 0), ("empty_layout", 0), ("short_hold", 0),
])
def test_visual_evidence_required_to_withdraw_a_prior(monkeypatch, future_anchor, condition, removed):
    at = 1000 if future_anchor else 0
    times = [420, 450, 480, 510, 540] if condition != "short_hold" else (
        [840, 870, 900, 930, 960] if future_anchor else [40, 70, 100, 130, 160])
    site = dict(detection_id="root", center_px=[28., 28.], center_plot=[15, 15], detector_score=.95)
    other = dict(detection_id="other", center_px=[56., 56.], detector_score=.99)
    portrait = np.full((64, 64, 3), 104, np.uint8)
    portrait[:, :14] = 48
    floor = portrait.copy()
    portrait[21:36, 21:36] = [50, 190, 90]
    if condition == "straight_wall":
        floor[:, 21:28] = 46
    images = {}
    frames, observations = [], []
    for t in sorted([at, *times]):
        root = t == at
        p = dict(position=[15, 15], life_state="alive", position_source="observed" if root else "prior_only",
                 method="v2_track_assignment" if root else "v2_last_or_next_location",
                 identity_status="assigned" if root else "ambiguous", observation_ids=["root"] if root else [],
                 support_ids=[] if root else ["root"], uncertainty={"radius_percent": 55})
        frames.append(dict(video_ms=t, round_uid="r", players=[p], view_valid=True,
                           validity=dict(cut=condition == "cut" and t == times[1])))
        images[t] = portrait if root or condition == "stationary" else floor.copy()
        if not root and condition == "local_gray_overlay":
            images[t][18:39, 18:39] = 170
        if not root and condition == "gray_overlay":
            images[t][:] = 104
        if not root and (condition == "colored_overlay" or condition == "transient_overlay" and t == times[1]):
            images[t][:] = [40, 70, 170]
        if root or t in times[::2]:
            boxes = [site] if root else [other]
            if condition == "overlap" and t == times[2]:
                boxes = [dict(other, center_px=[29., 29.])]
            if not root and condition == "empty_layout":
                boxes = []
            observations.append(dict(video_ms=t, round_uid="r", view_valid=True, detections=boxes))
    raw = dict(observations=observations)
    source = dict(avatar_diameter_px=16, registration=dict(rect=[0, 0, 50, 50]), media_path="clip")
    if condition == "allied":
        source["minimap_team_uid"] = "red"
    monkeypatch.setattr(vacated, "_crops_at", lambda path, rect, times: ((t, images[t]) for t in sorted(times)))
    routes = dict(frames=frames)
    assert vacated.withhold_vacated_priors(routes, raw, source) == removed
    if removed:
        for f in frames:
            if f["video_ms"] != at:
                p = f["players"][0]
                assert p["position"] is None and p["life_state"] == "alive" and p["break_before"]
                assert p["rejected_prior_id"] == "root" and "support_ids" not in p
        after = deepcopy(routes)
        assert vacated.withhold_vacated_priors(routes, raw, source) == 0
        assert routes == after
