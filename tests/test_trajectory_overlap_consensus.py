"""Synthetic native measurements for contact and curved occlusion recovery."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_gap_contacts import repair
from test_trajectory_gap_contacts import _scene
from test_trajectory_portrait_return import _p, _box, _move, _prior
from test_trajectory_sustained import Floor


class Surface(Floor):
    def distance_at(self, xy):
        return 6 if xy[0] > 90 else 0


def _bracket(kind):
    raw, d, src = _scene("other")
    b = 45 if kind == "turn" else 65
    for i in range(11, b):
        _prior(_p(d, i), "u-10", f"u-{b}")
        _box(raw, i)["visual_identity_scores"] = {}
    if kind == "turn":
        for i in range(11, b):
            _p(d, i)["position"] = [35 + 8 * (i - 10) / (b - 10), 30]
        for i in range(b, 80):
            _move(raw, d, i, 0, [43, 30])
        for i in (26, 27, 28):
            _box(raw, i).update(
                center_plot=[39, 33],
                visual_identity_scores={"u": 0.02 if i == 27 else 0.6},
            )
    else:
        for i in range(10, 66):
            _move(raw, d, i, 1, [35, 30 + min(4, (i - 10) * 0.3, (65 - i) * 0.3)])
        _p(d, b).update(identity_status="ambiguous", position_source="tracked")
    return raw, d, src


def _dropout(kind):
    raw, d, src = _scene("separation")
    b = 30 if kind == "closing_pair" else 70
    for i in range(b, 70):
        _p(d, i).update(
            method="v2_track_assignment",
            identity_status="assigned",
            position_source="observed",
            support_ids=[],
            observation_ids=[f"u-{i}"],
        )
        if i < 60:
            raw["observations"][i]["detections"].insert(
                0, dict(_box(raw, 70), detection_id=f"u-{i}")
            )
    if kind == "expired_overlap":
        _p(d, 9).update(method="expired_observer_prior", rejected_prior_id="u-70")
        for i in range(60, 71):
            _move(raw, d, i, 1, [35 + abs(63 - i) * 0.2, 30])
        for i in range(50, 60):
            _p(d, i, 1)["position"] = _box(raw, i, 0)["center_plot"] = [
                35 + (63 - i) * 0.18,
                30,
            ]
    if kind == "origin_pair":
        d["roster"][0]["agent"] = "omen"
        for i in range(10, 70):
            _p(d, i, 1)["position"] = [45, 31.5]
            _box(raw, i, int(i >= 60))["center_plot"] = [45, 31.5]
            if i >= 60:
                _box(raw, i).update(
                    center_plot=[45, 30],
                    visual_identity_scores={"u": 0.8 if i >= 67 else 0.03},
                )
        raw["observations"].pop(69)
    if kind == "closing_pair":
        for i in range(10, 30):
            _p(d, i)["support_ids"] = ["u-40"]
        for i in range(10, 40):
            for j in (1, 2):
                xy = [35 + (-1 if j == 1 else 1) * max(1, 2 - (i - 10) / 16), 30]
                _p(d, i, j)["position"] = _box(raw, i, j - int(i < 30))[
                    "center_plot"
                ] = xy
            if i >= 30:
                _p(d, i).update(
                    method="v2_visible_team_group",
                    identity_status="ambiguous",
                    identity_candidates=["u", "v", "w"],
                    position_source="group_shared",
                    observation_ids=[f"v-{i}", f"w-{i}"],
                    support_ids=["u-40"],
                    break_before=i == 30,
                )
    return raw, d, src


def _packed():
    raw, d, src = _scene("other")
    src["registration"]["homography"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for name in ("x", "y"):
        d["roster"].append(dict(player_uid=name, team_uid="A", agent=name))
        for i in range(80):
            for doc in (raw, d):
                doc["frames"][i]["players"].append(
                    dict(
                        _p(doc, i, 1), player_uid=name, observation_ids=[f"{name}-{i}"]
                    )
                )
            raw["observations"][i]["detections"].append(
                dict(
                    _box(raw, i, 1),
                    detection_id=f"{name}-{i}",
                    visual_identity_scores={name: 0.95},
                )
            )
    for i in range(45):
        for j in range(1, 5):
            _move(raw, d, i, j, [32 + j, 30])
        p = _p(d, i)
        if 6 <= i <= 14:
            p["position"] = [95, 30]
            if i == 10:
                p.update(
                    position_source="tracked",
                    identity_status="ambiguous",
                    identity_candidates=["u"],
                    identity_support_ids=["u-10"],
                )
                _box(raw, i).update(
                    center_plot=[95, 30],
                    center_px=[95, 30],
                    visual_team_uid=None,
                    detector_score=0.4,
                    visual_identity_scores={"u": 0.4},
                )
            else:
                _prior(p, "u-10")
        else:
            p.update(
                method="unsupported_identity_prior",
                identity_status="unassigned",
                position=None,
                position_source=None,
                observation_ids=[],
            )
        if i != 10:
            _box(raw, i)["visual_identity_scores"] = {}
        p["break_before"] = i in (6, 15)
    _p(d, 45).update(
        break_before=True, boundary_reason="unsupported_prior_reacquisition"
    )
    return raw, d, src


def _build(kind):
    if kind == "island":
        return _packed()
    if kind in ("turn", "approach"):
        return _bracket(kind)
    if kind == "confirmed_continuation":
        raw, d, src = _scene("continued")
        d["roster"][0]["agent"] = "phoenix"
        return raw, d, src
    return _dropout(kind)


CASES = [
    ("turn", 11, 45),
    ("approach", 11, 65),
    ("closing_pair", 10, 30),
    ("origin_pair", 10, 70),
    ("expired_overlap", 10, 70),
    ("confirmed_continuation", 10, 70),
    ("island", 6, 45),
]


@pytest.mark.parametrize("kind,a,b", CASES)
def test_changes_are_local_and_idempotent(kind, a, b):
    raw, d, src = _build(kind)
    orig, before = deepcopy((raw, d))
    result = repair(raw, d, src, surface=Surface())
    assert result["applied_cells"] == b - a
    assert [v["reason"] for v in result["windows"]] == [kind]
    assert raw == orig
    for i, f in enumerate(d["frames"]):
        if not a <= i < b:
            assert f == before["frames"][i]
            continue
        assert f["players"][1:] == before["frames"][i]["players"][1:]
        p = _p(d, i)
        assert p["life_state"] == "alive" and p["identity_status"] == "ambiguous"
        assert (
            not p["observation_ids"]
            and p["support_ids"]
            and not p.get("verified_displacement")
        )
    if kind == "origin_pair":
        assert (
            _p(d, b - 1)["break_before"]
            and _p(d, b - 1)["position"] == _p(before, b - 1)["position"]
        )
    if kind == "island":
        assert _p(d, 10)["rejected_observation_ids"] == ["u-10"]
    assert not repair(raw, d, src, surface=Surface())["applied_cells"]


@pytest.mark.parametrize("kind,a,b", CASES)
@pytest.mark.parametrize(
    "fault", ["life", "human", "native_cut", "conflict", "evidence"]
)
def test_missing_support_or_boundary_vetoes_entire_window(kind, a, b, fault):
    raw, d, src = _build(kind)
    i = (a + b) // 2
    if fault == "life":
        _p(d, i)["life_segment_id"] = 2
    elif fault == "human":
        _p(d, i)["provenance"] = {"human_confirmed": True}
    elif fault == "native_cut":
        raw["frames"][i]["cut"] = True
    elif fault == "conflict":
        _p(d, i)["identity_conflict"] = True
    elif kind == "turn":
        _box(raw, 27)["visual_identity_scores"] = {"v": 0.9}
    elif kind == "approach":
        _p(d, b + 2)["life_state"] = "dead"
    elif kind == "island":
        _p(d, 63, 2)["support_ids"] = ["u-10"]
    elif kind == "origin_pair":
        _box(raw, 67)["visual_team_uid"] = "B"
    elif kind == "confirmed_continuation":
        _box(raw, 40, 0)["visual_identity_scores"] = {}
    elif kind == "expired_overlap":
        _p(d, a - 1)["rejected_prior_id"] = "u-69"
    else:
        _p(d, b + 2)["identity_candidates"] = ["u", "v"]
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Surface())["applied_cells"]
    assert before == d


@pytest.mark.parametrize(
    "matrix", [None, [[1, 2]], [[0, 1, 2], [3, 4, 5], [6, 7, "bad"]]]
)
def test_packed_return_requires_calibration(matrix):
    raw, d, src = _packed()
    src["registration"]["homography"] = matrix
    assert not repair(raw, d, src, surface=Surface())["applied_cells"]


@pytest.mark.parametrize("fault", ["weak", "landing", "overlap", "view", "gap"])
def test_no_teleport_inference_without_two_distinct_sites(fault):
    raw, d, src = _dropout("origin_pair")
    if fault == "weak":
        _box(raw, 68)["visual_identity_scores"] = {"u": 0.7}
    elif fault == "landing":
        _box(raw, 71)["visual_team_uid"] = "B"
    elif fault == "overlap":
        _move(raw, d, 67, 2, [45, 31])
        _move(raw, d, 68, 2, [45, 31])
    elif fault == "view":
        raw["frames"][72]["cut"] = True
    else:
        _p(d, 69)["boundary_reason"] = "native_teleport_timing_unconfirmed"
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Surface())["applied_cells"]
    assert before == d
