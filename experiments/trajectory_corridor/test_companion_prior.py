"""Single-anchor estimates respect the native identity and motion constraints."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import companion_prior as rule


@pytest.fixture(autouse=True)
def surface(monkeypatch):
    floor = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: floor)


def _scene(backwards=False):
    roster = [
        dict(player_uid=uid, team_uid=team, agent=agent)
        for uid, team, agent in (
            ("p", "A", "sage"),
            ("g", "A", "skye"),
            ("a", "A", "fade"),
            ("b", "B", "sage"),
        )
    ]
    frames, native, ticks = [], [], []
    for i in range(23):
        stamp = dict(video_ms=100 * i, round_uid="round", view_valid=True)
        j = 22 - i if backwards else i
        players, detections = [], []
        for actor, xy in zip(
            roster, ([20, 30], [21 + 0.4 * (j - 4), 30], [38, 32], [21, 30])
        ):
            uid = actor["player_uid"]
            p = dict(player_uid=uid, life_state="alive", life_segment_id=1)
            if uid == "p" and j > 4:
                p.update(
                    position=[20, 30],
                    position_source="prior_only",
                    identity_status="ambiguous",
                    method="v2_last_or_next_location",
                    observation_ids=[],
                    support_ids=["p-4"],
                )
            else:
                oid = f"{uid}-{j}"
                p.update(
                    position=list(xy),
                    position_source="observed",
                    identity_status="assigned",
                    method="v2_track_assignment",
                    observation_ids=[oid],
                )
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=list(xy),
                        visual_team_uid=actor["team_uid"],
                        visual_identity_scores={uid: 0.9},
                        detector_score=0.91,
                    )
                )
            players.append(p)
        frames.append(dict(stamp, players=players))
        native.append(dict(stamp, players=deepcopy(players)))
        ticks.append(dict(stamp, detections=detections))
    provenance = dict(media_sha256="video", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        map_uid="m",
        frames=native,
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        roster=roster, map_uid="m", frames=frames, provenance=dict(upstream=provenance)
    )
    return raw, route, dict(map_name="haven", map_id="m", media_sha256="video")


def _plans(*scene, reserved=()):
    return rule.proposals(*scene, previous={"accepted": list(reserved)})


@pytest.mark.parametrize("backwards", [False, True])
def test_bounded_estimate_from_one_confirmed_end(backwards):
    scene = _scene(backwards)
    before = deepcopy(scene)
    (proposal,) = _plans(*scene)
    assert scene == before
    assert (proposal["player_uid"], proposal["guide_uid"]) == ("p", "g")
    assert proposal["anchor_ms"] == (1800 if backwards else 400)
    assert proposal["repaired_edges"] == 0
    points = proposal["points"]
    assert [p["video_ms"] for p in points] == list(
        range(0 if backwards else 500, 1800 if backwards else 2300, 100)
    )
    assert all(set(p) == {"video_ms", "position"} for p in points)
    path = [[20, 30]] + [p["position"] for p in (points[::-1] if backwards else points)]
    assert all(dist(a, b) <= 0.8 + 1e-8 for a, b in pairwise(path))
    assert path[8] == pytest.approx([22.1, 30])
    assert path[-1] == pytest.approx([24, 30])


def test_ambiguous_contact_even_with_a_nearer_guide():
    raw, route, source = _scene()
    route["frames"][4]["players"][2]["position"] = [20, 33]
    assert not _plans(raw, route, source)


@pytest.mark.parametrize("uid,ms", [("p", 300), ("p", 900), ("g", 1400)])
def test_do_not_use_replaced_points(uid, ms):
    claim = dict(player_uid=uid, points=[dict(video_ms=ms, position=[25, 32])])
    assert not _plans(*_scene(), reserved=[claim])


@pytest.mark.parametrize("group", ["accepted", "conflicts"])
def test_reviewed_teammate_invalidates_contact_but_rival_does_not(group):
    claim = dict(player_uid="a", points=[dict(video_ms=400, position=[20.1, 30])])
    previous = {"accepted": [], group: [claim]}
    assert not rule.proposals(*_scene(), previous=previous)
    claim["player_uid"] = "b"
    assert rule.proposals(*_scene(), previous=previous)


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"position_source": "observed", "position": [20, 31]},
        {"position_source": "tracked", "position": [20, 31]},
        {"observation_ids": ["extra"]},
        {"identity_status": "assigned"},
    ],
)
def test_prior_cannot_hide_native_measurement(backwards, change):
    scene = _scene(backwards)
    scene[0]["frames"][10]["players"][0].update(change)
    assert not _plans(*scene)


@pytest.mark.parametrize("actor", [0, 1])
def test_disagreeing_native_life_segment(actor):
    scene = _scene()
    for frame in scene[0]["frames"]:
        frame["players"][actor]["life_segment_id"] = 2
    assert not _plans(*scene)


def test_unknown_segment_at_anchor_cannot_join_two_lives():
    raw, route, source = _scene()
    for grid in (raw, route):
        grid["frames"][4]["players"][0]["life_segment_id"] = None
        for frame in grid["frames"][5:]:
            frame["players"][0]["life_segment_id"] = 2
    assert not _plans(raw, route, source)


def test_two_detections_of_same_guide_are_safe_until_another_player_claims_one():
    raw, route, source = _scene()
    tick = raw["observations"][10]
    tick["detections"].append(dict(tick["detections"][0], detection_id="alternate"))
    raw["frames"][10]["players"][1]["observation_ids"] = ["alternate"]
    assert _plans(raw, route, source)
    route["frames"][10]["players"][2]["observation_ids"] = ["alternate"]
    assert not _plans(raw, route, source)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("actor", [0, 1])
@pytest.mark.parametrize(
    "event",
    [
        "cut",
        "replay",
        "layout",
        "break",
        "boundary",
        "death",
        "return",
        "reviewed",
        "move",
        "wrong_life",
        "rejected",
    ],
)
def test_vetoes_in_capture_or_solution(index, actor, event):
    scene = _scene()
    f = scene[index]["frames"][10]
    p = f["players"][actor]
    if event == "cut":
        f["cut"] = True
    elif event == "replay":
        f["validity"] = dict(broadcast_replay=True)
    elif event == "layout":
        f["view_valid"] = False
    elif event == "break":
        p["break_before"] = True
    elif event == "boundary":
        p["boundary_reason"] = "cut"
    elif event == "death":
        p["life_state"] = "dead"
    elif event == "return":
        p["verified_life_return"] = True
    elif event == "reviewed":
        p["provenance"] = dict(human_confirmed=True)
    elif event == "move":
        p["verified_displacement"] = True
    elif event == "wrong_life":
        p["life_segment_id"] = 2
    else:
        p["rejected_observation_ids"] = ["g-10"]
    assert not _plans(*scene)


@pytest.mark.parametrize("field", ["visual_relocations", "possible_visual_relocations"])
@pytest.mark.parametrize("uid", ["p", "g"])
def test_relocation_can_land_later(field, uid):
    raw, route, src = _scene()
    raw[field] = [dict(player_uid=uid, video_ms=2450, previous_video_ms=2100)]
    assert not _plans(raw, route, src)


@pytest.mark.parametrize(
    "reason",
    [
        "cut",
        "duplicate",
        "suppressed",
        "other_portrait",
        "named",
        "sparse",
        "weak",
        "jump",
        "wrong_team",
    ],
)
def test_guide_requires_live_exclusive_evidence(reason):
    raw, route, src = _scene()
    ticks = raw["observations"]
    tick = ticks[11]
    det = tick["detections"][0]
    assert det["detection_id"] == "g-11"
    if reason == "cut":
        tick["cut"] = True
    elif reason == "duplicate":
        tick["detections"].append(deepcopy(det))
    elif reason == "suppressed":
        det["suppressed_uids"] = ["g"]
    elif reason == "other_portrait":
        tick["detections"].append(
            dict(
                detection_id="other",
                center_plot=[40, 40],
                visual_identity_scores={"p": 0.8},
                visual_team_uid="A",
            )
        )
    elif reason == "named":
        tick["detections"].append(
            dict(
                detection_id="pov",
                center_plot=[20, 30],
                named_pov_evidence={"player_uid": "p"},
            )
        )
    elif reason == "sparse":
        for f in route["frames"][10:16]:
            f["players"][1].update(method="v2_bracket", observation_ids=[])
    elif reason == "weak":
        for t in ticks:
            for d in t["detections"]:
                d["visual_identity_scores"] = {}
    elif reason == "jump":
        route["frames"][11]["players"][1]["position"] = [31, 30]
    else:
        det["visual_team_uid"] = "B"
    assert not _plans(raw, route, src)


@pytest.mark.parametrize(
    "kind",
    [
        "wrong_anchor",
        "second_anchor",
        "replacement",
        "reset",
        "named_observation",
        "limited",
        "map",
        "wrong_support",
        "identity",
        "guide_stays",
        "witness",
    ],
)
def test_abstains_when_assumptions_fail(kind):
    raw, route, source = _scene()
    frames = route["frames"]
    tip = frames[4]["players"][0]
    if kind == "wrong_anchor":
        raw["observations"][4]["detections"][0]["suppressed_uids"] = ["p"]
    elif kind == "second_anchor":
        frames[-1]["players"][0].update(tip)
    elif kind == "replacement":
        frames[-1]["players"][0].update(method="occluded_peer_prediction")
    elif kind == "reset":
        frames[7]["players"][0].update(break_before=True, boundary_reason="reacquired")
    elif kind == "named_observation":
        frames[10]["players"][0].update(observation_ids=["g-10"])
    elif kind == "limited":
        raw["minimap_team_uid"] = "A"
    elif kind == "map":
        source["map_name"] = "Bind"
    elif kind == "wrong_support":
        frames[8]["players"][0]["support_ids"] = ["a-4"]
    elif kind == "identity":
        frames[7]["players"][0]["identity_status"] = "assigned"
    elif kind == "guide_stays":
        for j in range(4, 23):
            frames[j]["players"][1]["position"] = [21, 30]
            det = next(
                x
                for x in raw["observations"][j]["detections"]
                if x["detection_id"] == f"g-{j}"
            )
            det["center_plot"] = [21, 30]
    elif kind == "witness":
        raw["frames"][3]["players"][0]["verified_displacement"] = True
    assert not _plans(raw, route, source)


def test_registered_map_required(monkeypatch):
    monkeypatch.setattr(rule, "load", lambda *_: None)
    assert not _plans(*_scene())


def test_do_not_fill_through_a_wall(monkeypatch):
    pixels = np.full((201, 201), 255, dtype=np.uint8)
    pixels[:, 44:48] = 0
    floor = Surface(pixels)
    monkeypatch.setattr(rule, "load", lambda *_: floor)
    assert not _plans(*_scene())
