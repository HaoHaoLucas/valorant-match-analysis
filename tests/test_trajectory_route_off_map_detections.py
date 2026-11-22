from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_surface as background


class Artwork:
    def distance_at(self, xy):
        return 3 if xy[0] > 85 else 0


SOURCE = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16)


def scenario():
    frames = []
    obs = []
    for i in range(7):
        xy = [91, 41] if i == 3 else [51, 50]
        key = f"native-{i}"
        p = dict(
            player_uid="p",
            position=xy,
            observation_ids=[key],
            identity_status="assigned",
            position_source="observed",
            life_state="alive",
        )
        frames.append(
            dict(round_uid="r", video_ms=200 * i, view_valid=True, players=[p])
        )
        obs.append(
            dict(
                round_uid="r",
                video_ms=200 * i,
                view_valid=True,
                detections=[
                    dict(
                        detection_id=key,
                        center_plot=xy,
                        detector_score=0.3 if i == 3 else 0.95,
                    )
                ],
            )
        )
    return dict(frames=frames, observations=obs), obs


def test_release_keeps_native_detection_and_life_evidence():
    raw, obs = scenario()
    original = deepcopy(raw)
    changed, report = background.release_isolated_background(
        raw, SOURCE, obs, Artwork()
    )
    assert raw == original and changed["observations"] is raw["observations"]
    assert [r["released_id"] for r in report] == ["native-3"]
    p = changed["frames"][3]["players"][0]
    assert (
        p["life_state"] == "alive"
        and p["position"] is None
        and not p["observation_ids"]
    )
    assert p["identity_status"] == "unassigned"
    assert all(
        f is g
        for i, (f, g) in enumerate(zip(raw["frames"], changed["frames"]))
        if i != 3
    )


@pytest.mark.parametrize(
    "why",
    [
        "registered",
        "no_surface",
        "confirmed",
        "strong",
        "repeated",
        "cut",
        "different_center",
        "missing_before",
        "different_round",
    ],
)
def test_preserve_supported_or_unverifiable_centers(why):
    raw, obs = scenario()
    p = raw["frames"][3]["players"][0]
    surface = Artwork()
    if why == "registered":
        p["position"] = [45, 45]
    if why == "no_surface":
        surface = None
    if why == "confirmed":
        p["provenance"] = {"human_confirmed": True}
    if why == "strong":
        obs[3]["detections"][0]["detector_score"] = 0.8
    if why == "repeated":
        obs[2]["detections"][0]["center_plot"] = [90, 41]
    if why == "cut":
        raw["frames"][2]["validity"] = {"cut": True}
    if why == "different_center":
        obs[3]["detections"][0]["center_plot"] = [30, 30]
    if why == "missing_before":
        obs[1]["detections"] = []
        obs[2]["detections"] = []
    if why == "different_round":
        raw["frames"][1]["round_uid"] = "previous"
    before = deepcopy(raw)
    result, changes = background.release_isolated_background(raw, SOURCE, obs, surface)
    assert changes == [] and result is raw and result == before
