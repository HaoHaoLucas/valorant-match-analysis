"""Reconnecting recurrent false centers must preserve the original uncertainty."""

from copy import deepcopy

import pytest

from test_trajectory_static_recovery import _box, _sample
from test_trajectory_sustained import Floor
from src.vod_enrichment.trajectory_opening_reconnect import repair


def _scene(*, opening=False):
    raw, routes, source = _sample(covered=True)
    frames = routes["frames"]
    frames[60]["players"][0]["boundary_reason"] = "unsupported_prior_reacquisition"
    for i, tick in enumerate(raw["observations"]):
        if 10 <= i < 60:
            continue
        if opening and i < 10:
            p = frames[i]["players"][0]
            p.update(
                position=[75, 80],
                life_state="unknown",
                conditional_alive=True,
                observation_ids=[f"false{i}"],
            )
            tick["detections"][-1] = _box(f"false{i}", [75, 80], team=None, score=0.02)
            frames[10]["players"][0]["break_before"] = False
        else:
            tick["detections"].append(_box(f"mark{i}", [75, 80], team=None, score=0.02))
    return raw, routes, source


@pytest.mark.parametrize("opening", [False, True])
def test_only_a_repeated_mark_is_replaced_by_a_checked_path(opening):
    raw, routes, source = _scene(opening=opening)
    frozen, original = deepcopy(raw), deepcopy(routes)
    report = repair(raw, routes, source, surface=Floor())
    assert report["applied_cells"] == (60 if opening else 50)
    (window,) = report["windows"]
    assert window["status"] == "accepted"
    assert window["reason"] == "recurring_stationary_reacquisition"
    assert raw == frozen
    for i, (old, new) in enumerate(
        zip(original["frames"], routes["frames"], strict=True)
    ):
        if i >= 60 or (not opening and i < 10):
            assert old == new
            continue
        assert old["players"][1:] == new["players"][1:]
        a, b = old["players"][0], new["players"][0]
        assert (
            b["identity_status"] == "ambiguous"
            and b["position_source"] == "extrapolated"
        )
        assert b["position"][0] == pytest.approx(25 + max(0, i - 30) * 0.15, abs=0.2)
        assert not b["observation_ids"]
        assert b["rejected_observation_ids"] == [f"false{i}"]
        assert not set(b["support_ids"]).intersection(window["rejected_roots"])
        assert all(
            a.get(k) == b.get(k)
            for k in (
                "life_state",
                "conditional_alive",
                "life_segment_id",
                "break_before",
            )
        )
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "defect",
    [
        "no_reset",
        "no_return",
        "no_recurrence",
        "prior_missing",
        "manual",
        "cut",
        "dead",
        "life_change",
        "displacement",
        "native_reset",
        "tracker_reset",
        "scope",
        "other_owner",
        "named",
        "conflicting",
        "gap",
        "weak",
        "source",
        "surface",
    ],
)
def test_original_remains_intact_on_conflict_or_missing_evidence(defect):
    raw, routes, source = _scene()
    frames = routes["frames"]
    ticks = raw["observations"]
    p = frames[35]["players"][0]
    surface = Floor()
    if defect == "no_reset":
        frames[60]["players"][0]["break_before"] = False
    elif defect == "no_return":
        for tick in ticks[62:]:
            tick["detections"][1]["visual_identity_scores"] = {}
    elif defect == "no_recurrence":
        for tick in ticks[:10] + ticks[60:]:
            tick["detections"].pop()
    elif defect == "prior_missing":
        for tick in ticks[:10]:
            tick["detections"][1]["visual_identity_scores"] = {}
    elif defect == "manual":
        p["provenance"] = {"human_confirmed": True}
    elif defect == "cut":
        raw["frames"][61]["cut"] = True
    elif defect == "dead":
        p["life_state"] = "dead"
    elif defect == "life_change":
        frames[60]["players"][0]["life_segment_id"] = 2
    elif defect == "displacement":
        p["verified_displacement"] = True
    elif defect == "native_reset":
        raw["frames"][35]["players"][0]["break_before"] = True
    elif defect == "tracker_reset":
        p.update(break_before=True, boundary_reason="teleport")
    elif defect == "scope":
        raw["minimap_team_uid"] = "A"
    elif defect == "other_owner":
        frames[-1]["players"][1]["support_ids"] = ["false27"]
    elif defect == "named":
        ticks[35]["detections"][-1]["named_pov_evidence"] = {"player_uid": "target"}
    elif defect == "conflicting":
        ticks[35]["detections"].append(_box("competing", [50, 30]))
    elif defect == "gap":
        for tick in ticks[25:40]:
            tick["detections"] = [
                d for d in tick["detections"] if d["detection_id"].startswith("false")
            ]
    elif defect == "weak":
        for tick in ticks[10:60]:
            tick["detections"][1].update(
                visual_team_uid="A", visual_identity_scores={"target": 0.98}
            )
    elif defect == "source":
        source["media_sha256"] = "wrong"
    elif defect == "surface":
        surface = None
    original = deepcopy(routes)
    assert not repair(raw, routes, source, surface=surface)["applied_cells"]
    assert routes == original


def test_equally_plausible_separated_tracks_do_not_break_the_tie():
    raw, routes, source = _scene()
    for i in range(10, 60):
        tick = raw["observations"][i]
        xy = [25 + max(0, i - 30) * 0.15, 30]
        tick["detections"] = tick["detections"][:2]
        for sign in (-1, 1):
            y = xy[1] + sign * min(4, (60 - i) * 0.4)
            tick["detections"].append(_box(f"fork-{i}-{sign}", [xy[0], y], score=0.6))
    original = deepcopy(routes)
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]
    assert routes == original
