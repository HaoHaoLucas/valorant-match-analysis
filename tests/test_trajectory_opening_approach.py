"""Synthetic pre-round overlap with one uncolored roster-completion mark."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_opening_approach as opening


class Floor:
    def distance_at(self, xy):
        return 0


def _images():
    rng = np.random.default_rng(42)
    target, peer = rng.integers(0, 180, size=(2, 15, 15, 1), dtype=np.uint8).repeat(
        3, axis=-1
    )
    frames = []
    for i in range(33):
        image = np.full((120, 120, 3), 80, np.uint8)
        x = min(64, 35 + i)
        if i < 31:
            cv2.circle(image, (x, 60), 9, (200, 240, 10), 2)
            image[53:68, x - 7 : x + 8] = target
        image[53:68, 73:88] = peer
        frames.append(image)
    return frames, target


@pytest.mark.parametrize(
    "issue", ["duplicate", "departure", "jump", "lost_peer", "no_texture", "none"]
)
def test_convergence_uses_whole_map_and_ordered_approach(issue):
    frames, target = _images()
    if issue == "duplicate":
        frames[5][10:25, 10:25] = target
    elif issue == "departure":
        frames[:-1] = reversed(frames[:-1])
    elif issue == "jump":
        frames[15] = frames[1]
    elif issue == "lost_peer":
        frames[-2][50:71, 70:91] = 0
    elif issue == "no_texture":
        target[:] = 0
    assert bool(opening._convergence(frames, [target] * 5, (80, 60))) == (
        issue == "none"
    )


def _round():
    roster = [
        dict(player_uid=u, team_uid="A", agent=u) for u in ("u", "p", "a", "b", "c")
    ]
    meta = dict(
        map_uid="m", asset_id="v", roster=roster, coordinate_space="plot_percent"
    )
    frames = []
    obs = []
    for i in range(85):
        t = 5000 + i * 100
        players = []
        boxes = []
        for j, r in enumerate(roster):
            uid = r["player_uid"]
            oid = f"{uid}-{i}"
            xy = [
                [10, 10] if i < 60 else [40, 50],
                [80 / 1.2, 50],
                [15 + i / 5, 30],
                [20 + i / 5, 60],
                [30 + i / 5, 80],
            ][j]
            state = dict(
                player_uid=uid,
                position=xy,
                life_state="alive",
                life_segment_id=1,
                identity_status="assigned",
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
            )
            if not j and i < 60 and i != 15:
                state.update(
                    position_source="prior_only",
                    method="v2_last_or_next_location",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=["u-15"],
                )
            elif not j and i == 60:
                state.update(
                    position=None,
                    position_source=None,
                    method=None,
                    observation_ids=[],
                    break_before=True,
                )
            else:
                boxes.append(
                    dict(
                        detection_id=oid,
                        center_plot=xy,
                        detector_score=0.4 if oid == "u-15" else 0.95,
                        visual_team_uid=None if oid == "u-15" else "A",
                        visual_identity_scores={uid: 0.97},
                    )
                )
            players.append(state)
        frames.append(
            dict(video_ms=t, round_uid="m-r002", players=players, view_valid=True)
        )
        obs.append(dict(video_ms=t, detections=boxes, view_valid=True))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="media"),
    )
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        media_sha256="media",
        roster=roster,
        map_id="m",
        avatar_diameter_px=18,
        intervals={"2": [5000, 14000]},
        registration=dict(
            rect=[0, 0, 120, 120],
            homography=[[100 / 120, 0, 0], [0, 100 / 120, 0], [0, 0, 1]],
        ),
    )
    return raw, routes, src


@pytest.mark.parametrize(
    "issue",
    [
        "none",
        "replay",
        "previous_round",
        "life",
        "cut",
        "team",
        "mirror",
        "missing",
        "moved",
        "timestamp",
        "digest",
        "human",
        "alternative",
    ],
)
def test_apply_only_with_bound_and_visible_pre_roll(monkeypatch, tmp_path, issue):
    raw, routes, src = _round()
    media = tmp_path / "video.mp4"
    if issue != "missing":
        media.touch()
    src["media_path"] = str(media)
    monkeypatch.setattr(
        opening, "media_sha256", lambda path: "wrong" if issue == "digest" else "media"
    )
    if issue == "replay":
        raw["broadcast_replay_intervals_ms"] = [[500, 1500]]
    if issue == "previous_round":
        src["intervals"]["1"] = [10, 2000]
    if issue == "life":
        routes["frames"][43]["players"][0]["life_state"] = "dead"
    if issue == "cut":
        raw["frames"][4]["cut"] = True
    if issue == "human":
        routes["frames"][44]["players"][0]["provenance"] = {"human_confirmed": True}
    if issue == "team":
        raw["observations"][15]["detections"][0]["visual_team_uid"] = "A"
    if issue == "mirror":
        src["roster"][3]["agent"] = "u"
    if issue == "moved":
        routes["frames"][11]["players"][1]["position"] = [20, 40]
    if issue == "alternative":
        raw["observations"][10]["detections"].append(
            dict(
                detection_id="extra",
                center_plot=[10, 50],
                detector_score=0.95,
                visual_team_uid="A",
                visual_identity_scores={"u": 0.97},
            )
        )

    def read(path, times, rect, scale):
        frames, target = _images()
        if len(times) == 33:
            return {t: (t, f) for t, f in zip(times, frames, strict=True)}
        frame = np.zeros_like(frames[0])
        frame[53:68, 41:56] = target
        return {t: (t + int(issue == "timestamp"), frame) for t in times}

    monkeypatch.setattr(opening, "crop_reader", read)
    before = deepcopy(routes)
    frozen = deepcopy(raw)
    if issue == "digest":
        with pytest.raises(ValueError, match="different video"):
            opening.repair(raw, routes, src, surface=Floor())
        assert routes == before
        return
    result = opening.repair(raw, routes, src, surface=Floor())
    assert raw == frozen
    if issue != "none":
        assert routes == before
        assert not result["applied_cells"]
        return
    assert result["applied_cells"] == 60
    assert len(result["windows"][0]["pre_roll_pts"]) == 33
    for f, g in zip(routes["frames"][:60], before["frames"][:60], strict=True):
        assert f["players"][1:] == g["players"][1:]
        q = f["players"][0]
        assert q["position"] == pytest.approx([80 / 1.2, 50])
        assert q["identity_status"] == "ambiguous" and not q["observation_ids"]
        assert q["support_ids"] and "u-15" not in q["support_ids"]
    assert routes["frames"][60:] == before["frames"][60:]
    assert opening.repair(raw, routes, src, surface=Floor())["applied_cells"] == 0
