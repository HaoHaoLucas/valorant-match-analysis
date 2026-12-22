"""A same-frame portrait resolves a split group without joining across it."""

from copy import deepcopy

import numpy as np
import pytest

from test_trajectory_sustained import Floor
from src.vod_enrichment import trajectory_track_group as group


def scene():
    roster = [
        dict(player_uid=u, team_uid="A", agent=u)
        for u in ("target", "peer", "third", "fourth", "fifth")
    ]
    meta = dict(
        asset_id="v", map_uid="m", roster=roster, coordinate_space="plot_percent"
    )
    frames, obs, images = [], [], {}
    for i in range(58):
        t = 50 * i
        boxes = []
        players = []
        image = np.zeros((400, 400, 3), np.uint8)

        def add(oid, idx, xy, score=0.98):
            center = [round(c * 4) for c in xy]
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    center_px=center,
                    detector_score=0.94,
                    visual_team_uid="A",
                    visual_identity_scores={roster[idx]["player_uid"]: score},
                )
            )
            x, y = center
            image[y - 9 : y + 10, x - 9 : x + 10] = (
                [230, 160, 200] if not idx else [30, 80, 40]
            )

        if i in (44, 45, 46, 48):
            add(f"free-{i}", 0, [20, 27.5])
        for idx, who in enumerate(roster):
            u = who["player_uid"]
            oid = f"{u}-{i}"
            xy = [[10, 30], [20, 30], [62, 40], [80, 75], [80, 50]][idx]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                identity_status="assigned",
                position=xy,
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
            )
            if idx or i < 20:
                if i == 19 and idx == 0:
                    p["position"] = xy = [21, 30]
                add(oid, idx, xy)
            elif i < 39:
                p.update(
                    method="v2_bracket",
                    observation_ids=[],
                    position_source="interpolated",
                    support_ids=["target-19", "target-39"],
                    position=[22 + i, 40],
                )
            elif i == 39:
                p.update(position=[60, 40], position_source="tracked")
                add(oid, 0, [60, 40], 0.65)
            elif i in (47, 49) or i >= 50:
                p.update(
                    position=None,
                    position_source=None,
                    method="unsupported_identity_prior",
                    observation_ids=[],
                    break_before=True,
                )
            else:
                p.update(
                    position=[62, 40],
                    position_source="group_shared",
                    observation_ids=[f"third-{i}"],
                    method="v2_visible_team_group",
                    identity_status="ambiguous",
                    support_ids=["target-39"],
                )
                if i == 48:
                    p.update(break_before=True, observation_ids=["third-48", "extra"])
                    add("extra", 2, [61, 39])
            players.append(p)
        frames.append(
            dict(video_ms=t, players=players, view_valid=True, round_uid="m-r001")
        )
        obs.append(dict(video_ms=t, view_valid=True, detections=boxes))
        images[t] = (t, image)
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="hash"),
    )
    for f in raw["frames"]:
        f["players"][0].pop("break_before", None)
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        map_id="m",
        roster=roster,
        avatar_diameter_px=18,
        media_sha256="hash",
        registration=dict(
            rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
        ),
    )
    return raw, routes, src, images


def test_preserves_break_and_uses_a_separate_portrait(monkeypatch):
    raw, d, src, images = scene()
    monkeypatch.setattr(group, "registered_crops", lambda *a: images)
    before = deepcopy(d)
    frozen = deepcopy(raw)
    receipt = group.repair(raw, d, src, surface=Floor())
    assert receipt["applied_cells"] == 28
    assert raw == frozen
    (window,) = receipt["windows"]
    assert set(window["rejected_roots"]) == {"target-39", "extra"}
    for i, f in enumerate(d["frames"]):
        prev = before["frames"][i]
        assert f["players"][1:] == prev["players"][1:]
        p = f["players"][0]
        if i == 48:
            assert p["break_before"] and p["support_ids"] == ["free-48"]
            assert p["rejected_observation_ids"] == ["extra"]
        elif 20 <= i <= 46:
            assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
            assert (
                "target-39" not in p["support_ids"]
                and "free-48" not in p["support_ids"]
            )
        else:
            assert f == prev
    assert not group.repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "opaque",
        "weak",
        "used",
        "death",
        "teleport",
        "gap",
        "raw_cut",
        "wrong_team",
        "reference",
        "break",
        "short",
        "unregistered",
        "foreign",
        "other",
        "weak_anchor",
        "human",
    ],
)
def test_no_partial_commit(monkeypatch, case):
    raw, d, src, images = scene()
    monkeypatch.setattr(group, "registered_crops", lambda *a: images)
    f = d["frames"]
    if case == "missing":
        images.clear()
    if case == "opaque":
        images[2400][1][:] = 0
    if case == "weak":
        raw["observations"][46]["detections"][0]["detector_score"] = 0.2
    if case == "used":
        f[48]["players"][3]["support_ids"] = ["free-48"]
    if case == "death":
        f[47]["players"][0]["life_state"] = "dead"
    if case == "teleport":
        f[48]["players"][0]["verified_displacement"] = True
    if case == "gap":
        f[47]["view_valid"] = False
    if case == "raw_cut":
        raw["frames"][36]["cut"] = True
    if case == "wrong_team":
        raw["observations"][48]["detections"][0]["visual_team_uid"] = "B"
    if case == "reference":
        f[50]["players"][0]["identity_support_ids"] = ["target-39"]
    if case == "break":
        f[48]["players"][0]["break_before"] = False
    if case == "short":
        f[30]["players"][0]["method"] = "v2_last_or_next_location"
    if case == "unregistered":
        src.pop("registration")
    if case == "foreign":
        f[49]["players"][1]["identity_support_ids"] = ["extra"]
    if case == "other":
        src["media_sha256"] = "other"
    if case == "weak_anchor":
        raw["observations"][19]["detections"][0]["detector_score"] = 0.3
    if case == "human":
        f[38]["players"][0]["provenance"] = {"human_confirmed": True}
    before = deepcopy(d)
    assert not group.repair(raw, d, src, surface=Floor())["applied_cells"]
    assert before == d


def test_rejected_detection_cannot_confirm_itself(monkeypatch):
    raw, routes, src, images = scene()
    monkeypatch.setattr(group, "registered_crops", lambda *a: images)
    portraits = group._portraits

    def circular(*args):
        hits, gallery = portraits(*args)
        gallery["target"][0] = "target-39"
        return hits, gallery

    monkeypatch.setattr(group, "_portraits", circular)
    before = deepcopy(routes)
    assert not group.repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert routes == before


def test_missing_media_declines_without_moving_any_player():
    raw, routes, src, _ = scene()
    before = deepcopy(routes)
    assert not group.repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert routes == before
