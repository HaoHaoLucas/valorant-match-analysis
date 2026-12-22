"""Check portrait evidence, ownership and boundaries on synthetic observer frames."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_gap_contacts import repair
from test_trajectory_gap_contacts import _scene
from test_trajectory_sustained import Floor


def _p(d, i, j=0):
    return d["frames"][i]["players"][j]


def _box(raw, i, j=0):
    return raw["observations"][i]["detections"][j]


def _move(raw, d, i, j, xy):
    _p(d, i, j)["position"] = xy
    _box(raw, i, j)["center_plot"] = xy


def _prior(p, *ids):
    p.update(
        method="v2_bracket" if len(ids) == 2 else "v2_last_or_next_location",
        position_source="interpolated" if len(ids) == 2 else "prior_only",
        observation_ids=[],
        support_ids=list(ids),
        identity_status="ambiguous",
    )


def _setup(kind):
    if kind == "landing":
        raw, d, src = _scene("bracket")
        for i in range(12):
            if i % 3 == 1:
                _p(d, i).update(method="native_portrait_evidence")
            else:
                _p(d, i).update(position_source="tracked")
            _box(raw, i)["visual_identity_scores"] = {"u": 0.74}
        return raw, d, src
    if kind == "departure":
        raw, d, src = _scene("bracket")
        _p(d, 11).update(
            position_source="tracked",
            method="native_omen_portrait_boundary",
            observation_ids=[],
            support_ids=["u-10"],
        )
        for i in range(12, 23):
            _p(d, i).update(
                position=None,
                position_source=None,
                method="native_teleport_occluded",
                identity_status="unassigned",
                support_ids=[],
            )
            _box(raw, i)["center_plot"] = [20, 30]
        _p(d, 23).update(
            break_before=True, boundary_reason="native_teleport_timing_unconfirmed"
        )
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="u",
                source="native_omen_portrait_boundary",
                evidence_id="move",
                kind="possible_visual_relocation",
                verified=False,
                round_uid="m-r001",
                asset_id="v",
                video_ms=1150,
                previous_video_ms=550,
                observation_ids=["u-10", "u-23"],
            )
        ]
        return raw, d, src
    if kind == "separation":
        raw, d, src = _scene("separation")
        for i in range(80):
            t = min(i, 60) * 115 + max(0, i - 60) * 60
            for f in (raw["frames"][i], raw["observations"][i], d["frames"][i]):
                f["video_ms"] = t
            if 60 <= i <= 70:
                _move(raw, d, i, 1, [35, 32])
            if 71 <= i <= 75:
                _p(d, i).update(
                    position_source="group_shared",
                    identity_status="ambiguous",
                    identity_candidates=["u", "v"],
                    method="v2_visible_team_group",
                    observation_ids=[f"v-{i}"],
                )
        return raw, d, src
    raw, d, src = _scene("other")
    if kind == "shared":
        for i in range(8, 13):
            _move(raw, d, i, 1, [40, 30])
            _move(raw, d, i, 0, [35, 30])
        _p(d, 10).update(
            position=[40, 30],
            position_source="group_shared",
            identity_status="ambiguous",
            observation_ids=["v-10"],
        )
        for i in range(11, 31):
            _prior(_p(d, i), "v-10", "u-31")
            if i < 18:
                _box(raw, i)["visual_identity_scores"] = {}
    elif kind == "companion":
        _move(raw, d, 7, 0, [45, 30])
        _p(d, 10).update(
            position=_p(d, 10, 1)["position"],
            observation_ids=[],
            support_ids=["v-10", "u-7"],
            method="occluded_peer_prediction",
            position_source="extrapolated",
            predicted_peer_uid="v",
            occlusion_anchors="one_sided",
            identity_status="ambiguous",
        )
        for i in range(11, 65):
            _prior(_p(d, i), "u-7", "u-65")
            _box(raw, i)["visual_identity_scores"] = {}
        _p(d, 11)["break_before"] = True
    elif kind == "released":
        _p(d, 10).update(position_source="tracked", identity_status="ambiguous")
        for i in range(11, 36):
            _prior(_p(d, i), "u-10")
            _box(raw, i)["visual_identity_scores"] = {}
        _move(raw, d, 23, 1, [39, 30])
        _box(raw, 23, 1)["visual_identity_scores"] = {"u": 0.45}
        for i in range(24, 36):
            _box(raw, i)["visual_identity_scores"] = {"u": 0.55}
            _box(raw, i)["center_plot"] = [39, 30]
            _move(raw, d, i, 2, [41, 30])
            _p(d, i, 1).update(
                position=[41, 30],
                position_source="group_shared",
                method="v2_visible_team_group",
                identity_status="ambiguous",
                identity_candidates=["v", "w"],
                support_ids=["v-23"],
                observation_ids=[f"w-{i}"],
            )
        for f in (d["frames"][36], raw["frames"][36], raw["observations"][36]):
            f["view_valid"] = False
        _p(d, 36).update(
            position=None, position_source=None, observation_ids=[], method=None
        )
    return raw, d, src


CASES = [
    ("landing", 13, 23),
    ("departure", 13, 23),
    ("separation", 10, 70),
    ("shared", 11, 31),
    ("companion", 11, 65),
    ("released", 11, 36),
]


@pytest.mark.parametrize("kind,start,end", CASES)
def test_only_supported_estimates_change(kind, start, end):
    raw, d, src = _setup(kind)
    original, before = deepcopy((raw, d))
    report = repair(raw, d, src, surface=Floor())
    assert report["applied_cells"] == end - start
    assert [w["reason"] for w in report["windows"]] == [kind]
    assert raw == original
    for i, (old, new) in enumerate(zip(before["frames"], d["frames"], strict=True)):
        if start <= i < end:
            assert old["players"][1:] == new["players"][1:]
            p = _p(d, i)
            assert p["identity_status"] == "ambiguous" and p["life_state"] == "alive"
            assert p["support_ids"] and not p["observation_ids"]
            assert not p.get("verified_displacement")
        else:
            assert old == new
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize("kind,start,end", CASES)
@pytest.mark.parametrize("blocker", ["cut", "life", "human", "evidence"])
def test_fail_closed(kind, start, end, blocker):
    raw, d, src = _setup(kind)
    i = (start + end) // 2
    if blocker == "cut":
        raw["frames"][i]["cut"] = True
    elif blocker == "life":
        _p(d, i)["life_segment_id"] = 2
    elif blocker == "human":
        _p(d, i)["provenance"] = {"human_confirmed": True}
    elif kind == "landing":
        _box(raw, 7)["visual_identity_scores"]["v"] = 0.4
    elif kind == "departure":
        raw["possible_visual_relocations"][0]["observation_ids"] = ["u-9", "u-23"]
    elif kind == "separation":
        _p(d, 73)["identity_candidates"] = ["w", "u"]
    elif kind == "shared":
        _box(raw, 12, 1)["visual_team_uid"] = "B"
    elif kind == "companion":
        _p(d, 10)["support_ids"] = ["v-9", "u-7"]
    elif kind == "released":
        _p(d, 25, 1)["support_ids"] = []
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert d == before
