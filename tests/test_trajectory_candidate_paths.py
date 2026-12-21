"""Whole-window candidate recovery, including conflict and ownership vetoes."""

from copy import deepcopy

import pytest
from test_trajectory_sustained import example
from src.vod_enrichment.trajectory_candidate_paths import repair


class Floor:
    def distance_at(self, xy):
        return 2.0 if xy[0] > 70 else 0.0


def box(oid, xy, uid, score=0.96):
    return dict(
        detection_id=oid,
        center_plot=xy,
        visual_team_uid="A",
        visual_identity_scores={uid: 0.98},
        detector_score=score,
    )


def sample(kind):
    raw, route, source = example()
    model = route["frames"][0]
    frames = route["frames"] = []
    observations = raw["observations"] = []
    a, b = (10, 60) if kind == "bidirectional_centers" else (65, 89)
    for i in range(100):
        fr = deepcopy(model)
        fr["video_ms"] = i * 100
        frames.append(fr)
        p, v, w = fr["players"]
        w.update(position=None, observation_ids=[])
        xy = [20 + 0.3 * i, 30]
        other = [xy[0], 31]
        v.update(position=other, observation_ids=[f"peer{i}"])
        ds = [box(f"peer{i}", other, "peer")]
        observations.append(dict(video_ms=i * 100, view_valid=True, detections=ds))
        p.update(position=xy, observation_ids=[f"own{i}"])
        if kind == "moving_double_center" and i == 4:
            p.update(
                position=other,
                position_source="group_shared",
                observation_ids=[f"peer{i}"],
            )
        elif kind == "moving_double_center" and 5 <= i < a:
            p.update(
                method="expired_observer_prior",
                position=None,
                position_source=None,
                observation_ids=[],
                break_before=True,
            )
            ds.append(box(f"free{i}", xy, "target"))
        elif a <= i <= b:
            p.update(
                position=[75, 75],
                method="v2_last_or_next_location",
                identity_status="ambiguous",
                position_source="prior_only",
                observation_ids=[],
                support_ids=["bad" + str(a + 5)],
                break_before=kind != "bidirectional_centers" and i == a,
            )
            if i == a + 5 or (kind == "bidirectional_centers" and i in (a + 7, a + 9)):
                p.update(
                    observation_ids=[f"bad{i}"],
                    support_ids=[],
                    position_source="tracked",
                    method="v2_track_assignment",
                )
                ds.append(box(f"bad{i}", [75, 75], "target", 0.55))
            if kind != "moving_double_center":
                ds.append(box(f"free{i}", xy, "target"))
        elif kind == "moving_double_center" and i > b:
            p.update(
                position=None,
                observation_ids=[],
                method="expired_observer_prior",
                break_before=True,
                position_source=None,
            )
        else:
            p["break_before"] = i == b + 1 and kind != "bidirectional_centers"
            ds.append(box(f"own{i}", xy, "target"))
    raw["frames"] = deepcopy(frames)
    return raw, route, source, a, b


@pytest.mark.parametrize(
    "kind", ["bidirectional_centers", "separating_foreground", "moving_double_center"]
)
@pytest.mark.parametrize(
    "case",
    [
        "apply",
        "cut",
        "death",
        "human",
        "relocation",
        "named",
        "team_scope",
        "yoru",
        "missing_evidence",
        "foreign_support",
    ],
)
def test_recovery_is_atomic_and_cannot_borrow_protected_evidence(kind, case):
    raw, route, src, a, b = sample(kind)
    q = route["frames"][a + 5]["players"][0]
    if case == "cut":
        raw["frames"][a + 3]["cut"] = True
    if case == "death":
        q["life_state"] = "dead"
    if case == "human":
        q["provenance"] = {"human_confirmed": True}
    if case == "relocation":
        q["verified_displacement"] = True
    if case == "named":
        raw["observations"][a + 1]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    if case == "team_scope":
        raw["minimap_team_uid"] = "A"
    if case == "yoru":
        route["roster"][0]["agent"] = "yoru"
    if case == "foreign_support":
        route["frames"][a + 2]["players"][1]["support_ids"] = [f"bad{a + 5}"]
    if case == "missing_evidence":
        for obs in raw["observations"]:
            obs["detections"] = [
                d for d in obs["detections"] if not d["detection_id"].startswith("free")
            ]
    native, old = deepcopy(raw), deepcopy(route)
    report = repair(raw, route, src, surface=Floor())
    assert raw == native
    if case != "apply":
        assert not report["applied_cells"] and old == route
        return
    assert report["applied_cells"] == b - a + 1
    assert report["windows"][0]["reason"] == kind
    for i, fr in enumerate(route["frames"]):
        if i < a or i > b:
            assert fr == old["frames"][i]
            continue
        assert fr["players"][1:] == old["frames"][i]["players"][1:]
        p = fr["players"][0]
        assert p["position"][0] < 60 and p["identity_status"] == "ambiguous"
        assert not p["observation_ids"] and p["support_ids"]
        assert not any(o.startswith("bad") for o in p["support_ids"])
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case", ["fork", "bad_end", "strong_island", "prior_cut", "return_cut", "rival"]
)
def test_candidate_vetoes(case):
    kind = {
        "prior_cut": "moving_double_center",
        "return_cut": "separating_foreground",
        "rival": "separating_foreground",
    }.get(case, "bidirectional_centers")
    raw, route, src, a, b = sample(kind)
    if case == "fork":
        raw["observations"][a + 17]["detections"].append(
            box("fork", [28.1, 30.1], "target")
        )
    if case == "bad_end":
        raw["observations"][b + 1]["detections"][-1]["visual_team_uid"] = "B"
    if case == "strong_island":
        for tick in raw["observations"]:
            for d in tick["detections"]:
                if d["detection_id"].startswith("bad"):
                    d["detector_score"] = 0.98
    if case == "prior_cut":
        raw["frames"][a - 10]["cut"] = True
    if case == "return_cut":
        raw["frames"][b + 2]["cut"] = True
    if case == "rival":
        raw["observations"][a + 7]["detections"].append(
            box("rival", [40, 65], "target")
        )
    old = deepcopy(route)
    report = repair(raw, route, src, surface=Floor())
    assert not report["applied_cells"] and old == route


@pytest.mark.parametrize(
    "kind", ["bidirectional_centers", "separating_foreground", "moving_double_center"]
)
def test_unused_center_with_foreign_identity_support_is_not_free(kind):
    raw, route, src, a, b = sample(kind)
    route["frames"][-1]["players"][1]["identity_support_ids"] = [
        f"free{i}" for i in range(len(route["frames"]))
    ]
    before = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == before
