import copy
from pathlib import Path

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_overlay as overlay


def scene():
    rng = np.random.default_rng(17)
    image = np.zeros((100, 100, 3), np.uint8)
    positions = [[20, 20], [50, 30], [75, 70], [25, 70]]
    for x, y in positions:
        image[y - 6 : y + 7, x - 6 : x + 7] = rng.integers(0, 255, (13, 13, 3), dtype=np.uint8)
    frames = []
    for i in range(3):
        players = [
            dict(
                player_uid=str(j),
                position=pos if i != 1 else None,
                life_state="alive",
                identity_status="assigned",
                position_source="observed" if i != 1 else None,
                life_segment_id="life",
                break_before=i != 0,
            )
            for j, pos in enumerate(positions)
        ]
        frames.append(
            dict(
                round_uid="r",
                video_ms=i * 40,
                view_valid=i != 1,
                validity=dict(layout_valid=True, registration_valid=True, cut=i == 1),
                players=players,
            )
        )
    reg = dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist())
    return frames, image, reg


@pytest.fixture
def pixels(monkeypatch):
    frames, image, reg = scene()
    monkeypatch.setattr(overlay, "_color", lambda *_: "teal")
    monkeypatch.setattr(
        overlay.smoke_layout,
        "check",
        lambda im, _: dict(coordinate_transform_valid=bool(im.any()), score=0.9),
    )
    monkeypatch.setattr(overlay, "map_image", lambda s: Path("/maps/web/public/minimaps/test.png"))
    monkeypatch.setattr(overlay.smoke_layout, "template", lambda *_: {})
    monkeypatch.setattr(
        overlay.appearance,
        "_crops_at",
        lambda path, rect, times: ((t, image.copy()) for t in times),
    )
    return frames, image, reg


def test_continuous_overlay_preserves_life_and_existing_centers(pixels):
    frames, image, reg = pixels
    source = dict(registration=reg, media_path="source", avatar_diameter_px=12)
    original = copy.deepcopy(frames)
    frames[1]["players"][3]["life_state"] = "dead"
    frames[2]["players"][1].update(identity_status="ambiguous", position_source="prior_only")
    routes = dict(frames=frames)
    overlay.apply(routes, dict(frames=original), source, None)
    assert len(routes["overlay_continuity"]) == 1
    assert frames[1]["validity"]["source_picture_cut"] and frames[1]["view_valid"]
    assert frames[1]["players"][0]["position_source"] == "tracked"
    assert frames[1]["players"][1]["position_source"] == "prior_only"
    assert frames[1]["players"][1]["identity_status"] == "ambiguous"
    assert frames[1]["players"][3]["position"] is None
    assert frames[2]["players"][3]["break_before"]
    assert [p["position"] for p in frames[2]["players"]] == [p["position"] for p in original[2]["players"]]
    snapshot = copy.deepcopy(routes)
    overlay.apply(routes, dict(frames=original), source, None)
    assert snapshot == routes


@pytest.mark.parametrize("barrier", ["cutaway", "moved", "single_cluster", "death", "teleport", "new_life"])
def test_missing_image_or_independent_portraits_cannot_join_a_cut(pixels, barrier):
    frames, image, reg = pixels
    images = [image, image.copy(), image]
    if barrier == "cutaway":
        images[1].fill(0)
    elif barrier == "moved":
        images[1] = np.roll(image, 20, axis=1)
    elif barrier == "single_cluster":
        for f in (frames[0], frames[-1]):
            for p in f["players"]:
                p["position"] = [20, 20]
    else:
        for p in frames[1]["players"][:2]:
            if barrier == "death":
                p["life_state"] = "dead"
            elif barrier == "teleport":
                p["verified_displacement"] = {"event": "teleport"}
            else:
                p["life_segment_id"] = "other"
    assert overlay.resolve(frames, images, reg, 12, {}, None) is None


@pytest.mark.parametrize(
    "reason",
    ["duration", "boundary", "other_round", "registration", "explicit", "reviewed"],
)
def test_window_respects_declared_view_and_round_barriers(reason):
    frames, _, _ = scene()
    if reason == "duration":
        frames[2]["video_ms"] = 400
    elif reason == "boundary":
        frames.pop()
    elif reason == "other_round":
        frames[2]["round_uid"] = "r2"
    elif reason == "registration":
        frames[1]["validity"]["registration_valid"] = False
    elif reason == "explicit":
        frames[1]["validity"]["evidence_ids"] = ["reviewed-invalid-span"]
    else:
        frames[1]["validity"]["human_confirmed"] = True
    assert list(overlay._windows(frames)) == []


def test_contradicting_portrait_vetoes_three_matching_teammates(pixels):
    frames, image, reg = pixels
    wrong = image.copy()
    x, y = frames[0]["players"][3]["position"]
    wrong[y - 7 : y + 8, x - 7 : x + 8] = 0
    assert overlay.resolve(frames, [image, wrong, image], reg, 12, {}, None) is None
