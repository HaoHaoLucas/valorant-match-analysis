"""Only revise Yoru when independent HUD and portrait evidence agree."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_yoru_tracks import repair
from test_trajectory_sustained import Floor, example


def _box(name, x):
    return dict(
        detection_id=name,
        center_plot=[x, 30],
        detector_score=0.95,
        visual_identity_scores={"target": 0.98},
        visual_team_uid="A",
    )


def _scene(switch):
    raw, route, src = example()
    route["roster"][0]["agent"] = "yoru"
    raw["route_hud"] = [
        dict(
            video_ms=t,
            hud_life=dict(
                slots=[
                    dict(
                        player_uid="target",
                        identity_status="assigned",
                        raw=dict(abilities=dict(ability_1=dict(charges=charge))),
                    )
                ]
            ),
        )
        for t, charge in [(300, 1), (400, 1), (500, 0), (600, 0)]
    ]
    frames, obs = [], []
    for i in range(75):
        f = deepcopy(route["frames"][0])
        f["video_ms"] = 100 * i
        p = f["players"][0]
        boxes = []
        old = 31.8 + 0.32 * max(0, min(i, 39) - 10)
        rival = 28.5 - 0.25 * (i - 10) - 0.1 * max(0, i - 45)
        if switch:
            x = old if i < 48 else 70
            if i == 48:
                p["break_before"] = True
            if 40 <= i < 58:
                boxes.append(_box(f"clone{i}", old))
            if 40 <= i < 48:
                p.update(
                    position_source="prior_only",
                    method="v2_last_or_next_location",
                    support_ids=["main39"],
                )
        else:
            x = 31.8 if i < 49 else 16.25
            if 49 <= i < 59:
                x = 31.8 - (i - 48) * (31.8 - 16.25) / 11
                p.update(
                    position_source="interpolated",
                    method="v2_bracket",
                    support_ids=["main48", "main59"],
                )
        if 10 <= i < (48 if switch else 59):
            boxes.append(_box(f"alt{i}", rival))
        p["position"] = [x, 30]
        p["observation_ids"] = []
        if p["position_source"] == "observed":
            p["observation_ids"] = [f"main{i}"]
            boxes.append(_box(f"main{i}", x))
        for peer in f["players"][1:]:
            peer["observation_ids"] = []
        frames.append(f)
        obs.append(dict(video_ms=100 * i, view_valid=True, detections=boxes))
    route["frames"] = frames
    raw["frames"] = deepcopy(frames)
    raw["observations"] = obs
    return raw, route, src


@pytest.mark.parametrize("switch", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "recover",
        "no_charge",
        "human",
        "life",
        "cut",
        "raw_cut",
        "verified",
        "claimed",
        "foreign_reference",
        "pov",
        "scoped",
        "other_agent",
    ],
)
def test_dual_portrait_changes_require_corroboration(switch, case):
    raw, route, source = _scene(switch)
    frames = route["frames"]
    q = frames[28]["players"][0]
    if case == "no_charge":
        raw["route_hud"] = []
    if case == "human":
        q["provenance"] = {"human_confirmed": True}
    if case == "life":
        q["life_segment_id"] = 2
    if case == "raw_cut":
        raw["frames"][27]["cut"] = True
    if case == "cut":
        raw["observations"][27]["cut"] = True
    if case == "verified":
        q["verified_displacement"] = True
    if case == "claimed":
        for i in range(11, 46):
            frames[i]["players"][1]["observation_ids"] = [f"alt{i}"]
    if case == "foreign_reference":
        frames[10]["players"][1]["support_ids"] = ["main28"]
    if case == "pov":
        raw["observations"][27]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    if case == "scoped":
        source["minimap_team_uid"] = "A"
    if case == "other_agent":
        route["roster"][0]["agent"] = "omen"
    before, native = deepcopy(route), deepcopy(raw)
    result = repair(raw, route, source, surface=Floor())
    assert native == raw
    if case != "recover":
        assert route == before and result["applied_cells"] == 0
        return
    end = 48 if switch else 59
    assert result["windows"][0]["reason"] == (
        "departing_portrait" if switch else "rejoining_portrait"
    )
    assert result["applied_cells"] == end - 10
    assert (
        frames[:10] == before["frames"][:10] and frames[end:] == before["frames"][end:]
    )
    assert frames[32]["players"][0]["position"][0] < 25
    for old, new in zip(before["frames"][10:end], frames[10:end], strict=True):
        assert old["players"][1:] == new["players"][1:]
        v = new["players"][0]
        assert (
            v["identity_status"] == "ambiguous"
            and v["position_source"] == "extrapolated"
        )
        assert v["support_ids"] and not v["observation_ids"]
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case", ["no_break", "vanished", "third", "arrival_cut", "unverified_landing"]
)
def test_after_switch_requires_two_independent_tracks(case):
    raw, route, source = _scene(True)
    if case == "no_break":
        route["frames"][48]["players"][0]["break_before"] = False
    if case == "arrival_cut":
        raw["observations"][49]["cut"] = True
    for i in range(48, 55):
        boxes = raw["observations"][i]["detections"]
        if case == "vanished":
            boxes.pop(0)
        if case == "third":
            boxes.append(_box(f"more{i}", 19))
        if case == "unverified_landing":
            boxes[-1]["detector_score"] = 0.4
    before = deepcopy(route)
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]
    assert before == route


@pytest.mark.parametrize("switch", [True, False])
def test_unowned_portrait_reserved_by_another_identity_is_not_independent(switch):
    raw, route, src = _scene(switch)
    route["frames"][61]["players"][1]["identity_support_ids"] = ["alt25"]
    before = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == before
