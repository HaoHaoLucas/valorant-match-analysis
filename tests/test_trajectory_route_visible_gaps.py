import copy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_visible_gaps as gaps


def clip(n):
    return {
        "roster": [{"player_uid": "subject", "team_uid": "red-side"}],
        "frames": [
            dict(
                round_uid="r",
                video_ms=i * 100,
                view_valid=True,
                validity=dict(layout_valid=True, registration_valid=True, cut=False),
                players=[
                    dict(
                        player_uid="subject",
                        position=None,
                        position_source=None,
                        identity_status="unassigned",
                        life_state="unknown",
                        break_before=True,
                    )
                ],
            )
            for i in range(n)
        ],
    }


def observe(frame, x):
    frame["players"][0].update(
        position=[x, 20],
        position_source="observed",
        identity_status="assigned",
        observation_ids=["named"],
    )


def cut(frame):
    frame["view_valid"] = False
    frame["validity"]["cut"] = True


SOURCE = dict(media_path="video", registration=dict(rect=[0, 0, 300, 300]), avatar_diameter_px=15)


@pytest.mark.parametrize("middle_visible", [False, True])
def test_cut_requires_same_outline_on_actual_middle_frame(monkeypatch, middle_visible):
    r = clip(3)
    a, b, c = r["frames"]
    observe(a, 10)
    observe(c, 12)
    cut(b)
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    for x in range(15, 300, 30):
        cv2.line(img, (x, 0), (x, 299), (180, 180, 180), 2)
    pics = [img, img if middle_visible else np.zeros_like(img), img]
    monkeypatch.setattr(gaps.visual, "_crops_at", lambda *args: zip([0, 100, 200], pics))
    gaps.apply(r, SOURCE, {})
    p = b["players"][0]
    if middle_visible:
        assert p["position"] == [11, 20] and p["identity_status"] == "ambiguous"
        assert p["observation_ids"] == [] and not p["break_before"]
    else:
        assert p["position"] is None


@pytest.mark.parametrize(
    "block",
    ["none", "enemy", "death", "camera", "displacement", "life", "fork", "stale"],
)
def test_opening_needs_a_continuous_same_team_path_to_a_named_player(monkeypatch, block):
    r = clip(52)
    f = r["frames"]
    cut(f[40])
    for i in range(41, 50):
        f[i]["players"][0].update(
            position=[20, 20], position_source="prior_only", identity_status="ambiguous"
        )
    observe(f[50], 20)
    observe(f[51], 20)
    if block == "death":
        f[44]["players"][0]["life_state"] = "dead"
    if block == "camera":
        f[44]["players"][0]["camera_gap_estimate"] = {"position": [20, 20]}
    if block == "displacement":
        f[44]["players"][0]["verified_displacement"] = {"verified": True}
    if block == "life":
        f[40]["players"][0]["life_segment_id"] = "a"
        f[44]["players"][0]["life_segment_id"] = "b"
    centers = dict(team_colors={"red": "red-side", "teal": "other"}, frames=[])
    for i in range(0, 50, 2):
        if block == "stale" and 35 <= i <= 46:
            continue
        x = 20 - 0.12 * (50 - i)
        samples = [dict(id=str(i), color="teal" if block == "enemy" else "red", position=[x, 20])]
        if block == "fork" and i == 46:
            samples = [
                dict(id="left", color="red", position=[x - 2.8, 20]),
                dict(id="right", color="red", position=[x + 2.8, 20]),
            ]
        centers["frames"].append(dict(video_ms=i * 100, detections=samples))
    original = copy.deepcopy(f[50]["players"][0])
    monkeypatch.setattr(gaps, "_visible_cuts", lambda *args: {40})
    gaps.apply(r, SOURCE, centers)
    p = f[0]["players"][0]
    if block == "none":
        assert p["position"] == [14, 20] and p["position_source"] == "prior_only"
        assert (
            p["conditional_alive"] and p["identity_status"] == "ambiguous" and not p["observation_ids"]
        )
        assert p["support"][0]["video_ms"] == 5000 and p["group_evidence_ids"]
        assert not f[10]["players"][0]["break_before"]
    else:
        assert p["position"] is None
    assert f[50]["players"][0] == original


def test_cut_prior_stops_at_death_and_does_not_backfill_a_new_life(monkeypatch):
    r = clip(7)
    observe(r["frames"][0], 20)
    cut(r["frames"][1])
    r["frames"][4]["players"][0]["life_state"] = "dead"
    monkeypatch.setattr(gaps, "_visible_cuts", lambda *args: {1})
    gaps.apply(r, SOURCE, {})
    states = [f["players"][0] for f in r["frames"]]
    assert [p["position"] for p in states] == [[20, 20]] * 4 + [None] * 3
    assert states[3]["uncertainty"]["radius_percent"] > states[1]["uncertainty"]["radius_percent"]


def test_short_interpolation_rejects_an_obstacle():
    r = clip(4)
    frames = r["frames"]
    observe(frames[0], 10)
    observe(frames[-1], 14)
    states = [f["players"][0] for f in frames]

    class Surface:
        def distance_at(self, xy):
            return 4 if 11 < xy[0] < 13 else 0

    gaps._short_gap(states, [0, 100, 200, 300], 1, 2, 0, 3, Surface())
    assert all(states[i]["position"] is None for i in (1, 2))
