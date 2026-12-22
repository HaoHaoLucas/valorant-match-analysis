"""Opening background evidence must fail closed outside an isolated overlap."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import example
from src.vod_enrichment.trajectory_track_spawn import repair


class Floor:
    def distance_at(self, xy):
        return 12 if xy[0] > 70 else 0


def scene(conditional=False):
    raw, routes, source = example()
    for i, frame in enumerate(routes["frames"]):
        p = frame["players"][0]
        boxes = raw["observations"][i]["detections"]
        if i < 10 or i in (30, 31):
            p.update(
                position=None,
                observation_ids=[],
                identity_status="unassigned",
                method="unsupported_identity_prior",
                break_before=True,
            )
            boxes.pop(0)
        elif i < 30:
            p["break_before"] = i == 10
            boxes.append(
                dict(
                    detection_id=f"spare-{i}",
                    center_plot=[21 + i / 10, 31],
                    visual_team_uid="A",
                    detector_score=0.9,
                )
            )
        elif i == 32:
            p.update(
                break_before=True, boundary_reason="unsupported_prior_reacquisition"
            )
        if conditional and i < 18:
            p.update(life_state="unknown", conditional_alive=True)
    raw["frames"] = deepcopy(routes["frames"])
    for f in raw["frames"]:
        f["players"][0].pop("break_before", None)
        f["players"][0].pop("boundary_reason", None)
    return raw, routes, source


@pytest.mark.parametrize("conditional", [False, True])
def test_only_disputed_background_changes(conditional):
    raw, routes, source = scene(conditional)
    before, native = deepcopy((routes, raw))
    report = repair(raw, routes, source, surface=Floor())
    assert report["applied_cells"] == 20
    (window,) = report["windows"]
    assert window["rejected_roots"] == ["target-2000"]
    assert window["calibration_ids"][:3] == [
        "target-3200",
        "target-3300",
        "target-3400",
    ]
    assert raw == native
    for i, (f, g) in enumerate(zip(before["frames"], routes["frames"], strict=True)):
        if not 10 <= i < 30:
            assert f == g
            continue
        assert f["players"][1:] == g["players"][1:]
        old, p = f["players"][0], g["players"][0]
        assert all(
            p.get(k) == old.get(k)
            for k in (
                "life_state",
                "conditional_alive",
                "life_segment_id",
                "break_before",
            )
        )
        assert not p["observation_ids"] and p["identity_status"] == "ambiguous"
        assert p["position"][1] == 31
        assert p["support_ids"] and all(o.startswith("peer-") for o in p["support_ids"])
        if conditional:
            assert all(
                (int(o.split("-")[1]) < 1800) == (i < 18) for o in p["support_ids"]
            )
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "surface",
        "scope",
        "recent",
        "no_gap",
        "live_root",
        "named",
        "rival",
        "cross_team",
        "borrowed",
        "no_spare",
        "short",
        "invalid",
        "cut",
        "other",
        "unknown",
        "segment",
        "life_return",
        "human",
        "death",
        "missing_return",
        "far_return",
        "conflicting_support",
        "protected_root",
        "raw_boundary",
        "other_owner",
        "return_cut",
        "interior_break",
        "transition",
        "peer_break",
        "prior_death",
        "moving",
        "peer_unknown",
    ],
)
def test_rejects_unverified_openings(case):
    raw, routes, source = scene()
    f = routes["frames"]
    obs = raw["observations"]
    target = f[19]["players"][0]
    root = obs[20]["detections"][0]
    floor = Floor()
    if case == "surface":
        floor = None
    elif case == "scope":
        raw["minimap_team_uid"] = "A"
    elif case == "recent":
        f[3]["players"][0]["position"] = [21, 30]
    elif case == "no_gap":
        f[10]["players"][0]["break_before"] = False
    elif case == "live_root":
        root["visual_identity_scores"]["target"] = 0.93
    elif case == "named":
        root["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "rival":
        obs[12]["detections"].append(
            dict(
                root,
                detection_id="rival",
                center_plot=[40, 40],
                visual_identity_scores={"target": 0.8},
                detector_score=0.8,
            )
        )
    elif case == "cross_team":
        for tick in obs[10:30]:
            tick["detections"][-1]["visual_team_uid"] = "B"
    elif case == "borrowed":
        f[31]["players"][1]["support_ids"] = [f"spare-{i}" for i in range(10, 30)]
    elif case == "no_spare":
        for tick in obs[10:30]:
            tick["detections"].pop()
    elif case == "short":
        f[14]["players"][0]["position"] = None
    elif case == "invalid":
        target["position"] = [110, 120]
    elif case == "cut":
        f[14]["cut"] = True
    elif case == "other":
        f[15]["players"][1]["life_state"] = "dead"
    elif case == "unknown":
        target["life_state"] = "unknown"
    elif case == "segment":
        f[31]["players"][0]["life_segment_id"] = 2
    elif case == "life_return":
        target["verified_life_return"] = True
    elif case == "human":
        raw["frames"][31]["players"][0]["provenance"] = {"human_confirmed": True}
    elif case == "death":
        f[31]["players"][0]["life_state"] = "dead"
    elif case == "missing_return":
        for tick in obs[34:]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif case == "far_return":
        for i in range(32, 40):
            obs[i]["detections"][0]["center_plot"] = [60, 60]
            f[i]["players"][0]["position"] = [60, 60]
    elif case == "conflicting_support":
        target["support_ids"].append("peer-1900")
    elif case == "protected_root":
        f[34]["players"][0]["identity_support_ids"] = ["target-2000", "target-3400"]
    elif case == "raw_boundary":
        raw["frames"][22]["players"][0]["verified_displacement"] = True
    elif case == "other_owner":
        f[20]["players"][2]["observation_ids"] = ["target-2000"]
    elif case == "return_cut":
        raw["frames"][31]["cut"] = True
    elif case == "interior_break":
        target["break_before"] = True
    elif case == "transition":
        target.update(life_state="unknown", conditional_alive=True)
    elif case == "prior_death":
        f[7]["players"][0]["life_state"] = "dead"
    elif case == "moving":
        target["position"] = [83, 75]
    elif case == "peer_unknown":
        f[15]["players"][1].update(life_state="unknown", conditional_alive=True)
    elif case == "peer_break":
        f[18]["players"][1]["break_before"] = True
    else:
        raise AssertionError(case)
    saved = deepcopy(routes)
    assert not repair(raw, routes, source, surface=floor)["applied_cells"]
    assert routes == saved
