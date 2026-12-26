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


def _scene(backwards=False, *, exit_shot=False, mirror=False):
    roster = [
        dict(player_uid=uid, team_uid=team, agent=agent)
        for uid, team, agent in (
            ("p", "A", "sage"),
            ("g", "A", "skye"),
            ("a", "A", "fade"),
            ("b", "B", "sage"),
        )
    ]
    times = [i * 100 for i in range(23)]
    if exit_shot:
        times.extend([2250, 2300, 2400, 2500])
        roster.append(dict(player_uid="c", team_uid="B", agent="raze"))
    frames, native, ticks = [], [], []
    for i in range(len(times)):
        j = len(times) - 1 - i if backwards else i
        stamp = dict(
            video_ms=times[-1] - times[j] if backwards else times[j],
            round_uid="round",
            view_valid=True,
        )
        positions = [[20, 30], [21 + 0.4 * (j - 4), 30], [38, 32], [21, 30]]
        if exit_shot:
            # A second teammate passes the stationary anchor and departs
            # in the opposite direction. Two other portraits stay visible.
            positions.append([47, 70])
            positions[2] = [18 - 0.4 * max(0, j - 13), 30 + 0.4 * max(0, 13 - j)]
            if j == 23:
                stamp["cut"] = True
            if j >= 24:
                positions[0] = [16, 30]
        players, detections = [], []
        for actor, xy in zip(roster, positions, strict=True):
            if mirror:
                xy = [100 - xy[0], xy[1]]
            uid = actor["player_uid"]
            p = dict(player_uid=uid, life_state="alive", life_segment_id=1)
            if j == 23:
                p.update(
                    position=None,
                    life_state="unknown",
                    identity_status="unassigned",
                    observation_ids=[],
                )
            elif uid == "p" and j > 4 and j < 23:
                p.update(
                    position=list(xy),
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


@pytest.mark.parametrize("formerly_close", [False, True])
def test_unrelated_reviewed_peer_must_be_distant_before_and_after(formerly_close):
    scene = _scene()
    if formerly_close:
        scene[1]["frames"][4]["players"][2]["position"] = [20.5, 30]
    claim = dict(player_uid="a", points=[dict(video_ms=400, position=[42, 40])])
    plans = _plans(*scene, reserved=[claim])
    assert bool(plans) is (not formerly_close)
    assert not rule.proposals(
        *scene, previous=dict(accepted=[claim], conflicts=[claim])
    )


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("diameter,limit", [(None, 3.25), (15, 3.75)])
def test_distant_review_preserves_the_guides_clearance(backwards, diameter, limit):
    raw, route, source = _scene(backwards)
    if diameter:
        source.update(
            registration=dict(rect=[0, 0, 300, 300]), avatar_diameter_px=diameter
        )
    t = 1800 if backwards else 400
    claim = dict(player_uid="a", points=[dict(video_ms=t, position=[45, 30])])
    (plan,) = _plans(raw, route, source, reserved=[claim])
    assert plan["guide_uid"] == "g"
    points = {p["video_ms"]: p["position"] for p in plan["points"]}
    assert any(x != [20, 30] for x in points.values())
    for f in route["frames"]:
        if f["video_ms"] not in points:
            continue
        original, guide = (p["position"] for p in f["players"][:2])
        new = points[f["video_ms"]]
        assert dist(new, guide) >= min(limit, dist(original, guide)) - 1e-8


def test_distant_review_with_no_room_to_move_abstains():
    raw, route, source = _scene()
    for i, (old, new, tick) in enumerate(
        zip(raw["frames"], route["frames"], raw["observations"], strict=True)
    ):
        xy = [21 + 0.1 * (i - 4), 30]
        for frame in (old, new):
            frame["players"][1]["position"] = xy
        next(d for d in tick["detections"] if d["detection_id"] == f"g-{i}")[
            "center_plot"
        ] = xy
    assert _plans(raw, route, source)
    claim = dict(player_uid="a", points=[dict(video_ms=400, position=[45, 30])])
    assert not _plans(raw, route, source, reserved=[claim])


@pytest.mark.parametrize(
    "edited", [None, [20.1, 30], [23.3, 30], [True, 40], [float("nan"), 40]]
)
def test_ambiguous_or_missing_peer_evidence_cannot_validate_contact(edited):
    raw, route, src = _scene()
    route["frames"][4]["players"][1]["position"] = [23, 30]
    assert _plans(raw, route, src)
    claim = dict(player_uid="a", points=[dict(video_ms=400, position=edited)])
    assert not _plans(raw, route, src, reserved=[claim])


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
def test_confirmed_companion_change_is_local_and_symmetric(backwards, mirror):
    scene = _scene(backwards, exit_shot=True, mirror=mirror)
    before = deepcopy(scene)
    (plan,) = _plans(*scene)
    assert scene == before
    assert (plan["guide_uid"], plan["exit_guide_uid"]) == ("g", "a")
    assert plan["handoff_ms"] == (1200 if backwards else 1300)
    assert plan["return_ms"] == (200 if backwards else 2300)
    # The original identity and timestamps are the only output slots.
    raw, route, _ = scene
    expected = [
        f["video_ms"]
        for f in route["frames"]
        if f["players"][0].get("position_source") == "prior_only"
    ]
    assert plan["player_uid"] == "p"
    assert [pt["video_ms"] for pt in plan["points"]] == expected
    assert all(set(pt) == {"video_ms", "position"} for pt in plan["points"])
    points = plan["points"][::-1] if backwards else plan["points"]
    path = [[100 - x if mirror else x, y] for x, y in (pt["position"] for pt in points)]
    assert path[:8] == [[20, 30]] * 8
    assert path[-1][0] < 17
    assert all(dist(a, b) <= 0.8 + 1e-8 for a, b in pairwise(path))

    # Change both return positions without changing the association.
    # The original shot's estimates must be exactly identical.
    def at(j):
        return len(raw["frames"]) - 1 - j if backwards else j

    for j in (24, 25, 26):
        for actor in (0, 2):
            for grid in (raw, route):
                grid["frames"][at(j)]["players"][actor]["position"][1] += 0.4
            raw["observations"][at(j)]["detections"][actor]["center_plot"][1] += 0.4
    assert _plans(*scene) == [plan]


def test_reappearance_uses_the_first_observation_not_its_leading_prior():
    raw, route, src = _scene(exit_shot=True)
    raw["observations"][24]["detections"].pop(0)
    raw["frames"][24]["players"][0].update(
        position=None,
        position_source=None,
        identity_status="unassigned",
        observation_ids=[],
    )
    prior = route["frames"][24]["players"][0]
    prior.update(
        method="v2_last_or_next_location",
        position_source="prior_only",
        identity_status="ambiguous",
        observation_ids=[],
        support_ids=["p-25"],
    )
    (plan,) = _plans(raw, route, src)
    assert plan["return_ms"] == 2400
    assert plan["end_ms"] == 2200
    prior["support_ids"] = ["other"]
    assert _plans(raw, route, src) == _plans(*_scene())


@pytest.mark.parametrize(
    "reason",
    [
        "same_guide",
        "rival",
        "reviewed",
        "unconfirmed",
        "lost_pivot",
        "reviewed_pivot",
        "missing_second_vote",
        "unverified_agent",
        "reset",
        "replay",
        "native_cut",
        "detector_replay",
        "identity_conflict",
        "dead",
        "life_change",
        "protected",
        "relocation",
        "missing_member",
        "kill",
        "long_gap",
    ],
)
def test_disputed_return_keeps_the_original_single_shot_estimate(reason):
    raw, route, src = _scene(exit_shot=True)
    reserved = []
    if reason == "same_guide":
        for grid in (raw, route):
            grid["frames"][24]["players"][0]["position"] = [28, 30]
        raw["observations"][24]["detections"][0]["center_plot"] = [28, 30]
    elif reason == "rival":
        for grid in (raw, route):
            grid["frames"][24]["players"][1]["position"] = [15, 30]
    elif reason == "reviewed":
        reserved = [
            dict(player_uid="a", points=[dict(video_ms=2300, position=[14, 30])])
        ]
    elif reason == "unconfirmed":
        for tick in raw["observations"][24:]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif reason == "reviewed_pivot":
        reserved = [
            dict(player_uid="a", points=[dict(video_ms=1300, position=[18, 30])])
        ]
    elif reason == "missing_second_vote":
        for tick in raw["observations"][25:]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif reason == "unverified_agent":
        raw["roster"][2]["agent"] = None
        route["roster"][2]["agent"] = None
    elif reason == "lost_pivot":
        pivot = next(
            d
            for d in raw["observations"][13]["detections"]
            if d["detection_id"] == "a-13"
        )
        pivot["visual_identity_scores"] = {}
    elif reason == "reset":
        for j in range(24, 27):
            for grid in (raw, route):
                grid["frames"][j]["players"][4]["position"] = [80, 20]
            raw["observations"][j]["detections"][4]["center_plot"] = [80, 20]
    elif reason == "replay":
        raw["frames"][23]["validity"] = dict(broadcast_replay=True)
    elif reason == "detector_replay":
        raw["observations"][23]["broadcast_replay"] = True
    elif reason == "identity_conflict":
        raw["frames"][23]["players"][2]["identity_conflict"] = True
    elif reason == "native_cut":
        raw["frames"][23]["cut"] = False
    elif reason == "dead":
        raw["frames"][23]["players"][0]["life_state"] = "dead"
    elif reason == "life_change":
        for grid in (raw, route):
            for f in grid["frames"][24:]:
                f["players"][0]["life_segment_id"] = 2
    elif reason == "protected":
        route["frames"][24]["players"][2]["verified_displacement"] = True
    elif reason == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="a", video_ms=2400, previous_video_ms=2100)
        ]
    elif reason == "missing_member":
        raw["frames"][23]["players"].pop(2)
    elif reason == "kill":
        raw["killfeed_evidence"] = dict(events=[dict(player_uid="p", video_ms=2250)])
    elif reason == "long_gap":
        for stream in (raw["frames"], route["frames"], raw["observations"]):
            for f in stream[24:]:
                f["video_ms"] += 1000
    assert _plans(raw, route, src, reserved=reserved) == _plans(*_scene())


def test_registered_map_required(monkeypatch):
    monkeypatch.setattr(rule, "load", lambda *_: None)
    assert not _plans(*_scene())


def test_do_not_fill_through_a_wall(monkeypatch):
    pixels = np.full((201, 201), 255, dtype=np.uint8)
    pixels[:, 44:48] = 0
    floor = Surface(pixels)
    monkeypatch.setattr(rule, "load", lambda *_: floor)
    assert not _plans(*_scene())
