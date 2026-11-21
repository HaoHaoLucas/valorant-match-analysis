import copy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_arcs as arcs


def icon(image, xy, color=(30, 30, 225)):
    cv2.circle(image, xy, 9, color, -1)
    cv2.circle(image, xy, 6, (115, 110, 105), -1)


def detection(x, y, key):
    return dict(id=key, color="red", position=[x, y], center_px=[x, y])


def scene(two=True):
    image = np.full((100, 100, 3), 66, np.uint8)
    if two:
        icon(image, (47, 50))
    icon(image, (34, 50))
    return image


def test_union_returns_exposed_center_with_pixel_witnesses():
    seen = detection(34, 50, "front")
    fits = arcs.propose(scene(), [seen], "red", [seen], 18)
    assert len(fits) == 1
    fit = fits[0]
    assert np.linalg.norm(np.array(fit["center_px"]) - [47, 50]) <= 1.5
    assert fit["touching_detections"] == ["front"] and len(fit["arc_bins"]) >= 15
    assert not arcs.propose(scene(), [seen, detection(47, 50, "back")], "red", [seen], 18)


@pytest.mark.parametrize("distractor", ["arrow", "wall", "opponent", "covered", "border"])
def test_no_extra_center_for_distractors(distractor):
    image = scene(False)
    seen = detection(34, 50, "front")
    if distractor == "arrow":
        cv2.fillConvexPoly(image, np.array([[38, 43], [51, 48], [38, 56]]), (30, 30, 225))
    if distractor == "wall":
        cv2.line(image, (46, 19), (46, 81), (30, 30, 225), 2)
    if distractor == "opponent":
        icon(image, (47, 50), (200, 220, 30))
    if distractor == "border":
        image = image[:, 32:]
        seen = detection(2, 50, "front")
    assert not arcs.propose(image, [seen], "red", [seen], 18)


def fixture(ambiguous=False):
    names = ["hidden", "front"] + (["other"] if ambiguous else [])
    roster = [dict(player_uid=u, team_uid="a") for u in names]
    frames = []
    rows = []
    for i, t in enumerate([0.0, 100.0, 200.0, 300.0, 400.0]):
        players = []
        for u in names:
            observed = i in (0, 4) or u == "front"
            xy = [34, 50] if u == "front" else [47, 50]
            players.append(
                dict(
                    player_uid=u,
                    position=xy if observed else None,
                    life_state="alive",
                    position_source="observed" if observed else None,
                    observation_ids=[u + str(i)] if observed else [],
                    identity_status="assigned" if observed else "unassigned",
                )
            )
        frames.append(dict(round_uid="r", video_ms=t, players=players, view_valid=True))
        if 0 < i < 4:
            rows.append(dict(video_ms=t, detections=[detection(34, 50, "front" + str(i))]))
    source = dict(
        media_path="fixture",
        avatar_diameter_px=18,
        registration=dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist()),
    )
    centers = dict(frames=rows, team_colors={"red": "a"})
    return dict(frames=frames, roster=roster), source, centers


@pytest.mark.parametrize(
    "barrier", ["none", "identity_tie", "death", "cut", "displacement", "reviewed", "single_frame"]
)
def test_repeated_arcs_require_one_bracketed_owner_for_route_updates(monkeypatch, barrier):
    b, src, cs = fixture(barrier == "identity_tie")
    frames = b["frames"]
    if barrier == "death":
        frames[2]["players"][0]["life_state"] = "dead"
    if barrier == "cut":
        frames[2]["validity"] = {"cut": True}
    if barrier == "displacement":
        frames[2]["players"][0]["verified_displacement"] = {"ability": "teleport"}
    if barrier == "reviewed":
        frames[2]["players"][0]["provenance"] = {"human_confirmed": True}
    if barrier == "single_frame":
        cs["frames"] = cs["frames"][1:2]
    original = copy.deepcopy(frames)
    monkeypatch.setattr(
        arcs.visual, "_crops_at", lambda path, rect, times: ((t, scene()) for t in sorted(times))
    )
    hits = arcs.apply(b, src, cs)
    if barrier == "none":
        assert len(hits) == 3 and all(h["route_uid"] == "hidden" for h in hits)
        for i in (1, 2, 3):
            p = frames[i]["players"][0]
            assert p["position_source"] == "tracked" and p["identity_status"] == "ambiguous"
            assert p["support"][-1]["arc_ids"] and p["observation_ids"] == []
        assert frames[0] == original[0] and frames[4] == original[4]
    else:
        assert frames == original
        if barrier == "identity_tie":
            assert len(hits) == 3 and all(
                len(h["candidate_uids"]) == 2 and "route_uid" not in h for h in hits
            )
    assert all(f["players"][1] == o["players"][1] for f, o in zip(frames, original))


@pytest.mark.parametrize("mode", ["static_bridge", "wrong_shared_center", "blocked_surface"])
def test_preserve_good_bridges_and_require_reachable_geometry(monkeypatch, mode):
    b, src, cs = fixture()
    positions = [[47.0, 50.0], [34.0, 50.0]]
    for f in b["frames"][1:-1]:
        p = f["players"][0]
        if mode != "blocked_surface":
            p.update(
                position=positions[mode == "wrong_shared_center"],
                position_source="group_shared",
                identity_status="ambiguous",
            )
    before = copy.deepcopy(b)

    class Wall:
        def distance_at(self, point):
            return 2.0 if 46 <= point[0] <= 48 else 0.0

    monkeypatch.setattr(arcs.visual, "_crops_at", lambda p, r, ts: ((t, scene()) for t in sorted(ts)))
    found = arcs.apply(b, src, cs, Wall() if mode == "blocked_surface" else None)
    if mode == "wrong_shared_center":
        assert found and all(h["route_uid"] == "hidden" for h in found)
        assert b["frames"][2]["players"][0]["position"][0] >= 46
    else:
        assert before == b


def test_track_links_abstain_when_two_rims_cross_or_change_color():
    a = dict(id="a", track=1, center_px=[10, 10], color="red")
    b = dict(id="b", track=2, center_px=[18, 10], color="red")
    c = dict(id="c", center_px=[13, 10], color="red")
    assert arcs._unbranched([a, b], [c], 8) == {}
    assert arcs._unbranched([a], [c, dict(c, id="d")], 8) == {}
    assert arcs._unbranched([a], [dict(c, color="teal")], 8) == {}
