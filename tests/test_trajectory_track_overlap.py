"""A mirrored portrait can supply identity evidence without owning the route."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import Floor, example
from src.vod_enrichment.trajectory_branch_paths import _retained_owners
from src.vod_enrichment.trajectory_observer_index import ObserverIndex
from src.vod_enrichment.trajectory_track_overlap import repair


def scene(*, badge=False):
    raw, routes, src = example()
    routes["roster"][2]["agent"] = "target"
    for i, tick in enumerate(raw["observations"]):
        target, peer, other = routes["frames"][i]["players"]
        other["position"] = [75, 75]
        tick["detections"][-1]["center_plot"] = [75, 75]
        if i == 20:
            peer["identity_support_ids"] = ["target-2000"]
        if 21 <= i <= 26:
            oid = other["observation_ids"][0]
            tick["detections"][-1]["visual_team_uid"] = None if badge else "B"
            for state in (target, other):
                state.update(
                    position_source="group_shared",
                    observation_ids=[oid],
                    method="v2_track_assignment",
                )
        if badge and 12 <= i <= 25:
            raw.setdefault("spike_carrier_samples", {})[str(100 * i)] = dict(
                player_uid="target",
                video_ms=100 * i,
                center=[22, 30],
                radius_percent=4,
                method="named_hud_and_minimap_spike",
                evidence_ids=[str(i)],
                hud_badge_score=0.85,
            )
    raw["frames"] = deepcopy(routes["frames"])
    return raw, routes, src


@pytest.mark.parametrize("badge", [True, False])
def test_preserve_identity_references_and_opponent_track(badge):
    raw, routes, src = scene(badge=badge)
    original, before = deepcopy((raw, routes))
    result = repair(raw, routes, src, surface=Floor())
    assert raw == original
    assert result["applied_cells"] == 20
    (window,) = result["windows"]
    assert window["identity_only_ids"] == ["target-2000"]
    assert window["badge_conflict"] == badge
    assert set(window["attribution_only_ids"]) == set(window["rejected_roots"])
    for i, (a, b) in enumerate(zip(before["frames"], routes["frames"], strict=True)):
        if not 10 <= i < 30:
            assert a == b
            continue
        assert a["players"][1:] == b["players"][1:]
        target = b["players"][0]
        assert target["position"][0] < 24
        assert target["identity_status"] == "ambiguous"
        assert not target["observation_ids"]
        assert target["support_ids"] and set(target["support_ids"]).isdisjoint(
            window["rejected_roots"]
        )
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "foreign_position",
        "outside_target",
        "foreign_neighbor",
        "suppressed",
        "missing_opponent",
        "agent",
        "non_shared",
        "weak_return",
        "weak_start",
        "peer_gap",
        "unnamed",
        "human",
        "life",
        "raw_break",
        "break",
        "verified",
        "cut",
        "scope",
        "named",
        "outlying",
        "no_badge_or_colour",
        "opponent_boundary",
    ],
)
def test_reject_unsupported_overlap(case):
    raw, routes, src = scene()
    fs = routes["frames"]
    obs = raw["observations"]
    if case in ("foreign_position", "foreign_neighbor"):
        key = "support_ids" if case == "foreign_position" else "native_neighbor_ids"
        fs[20]["players"][1][key] = ["target-2000"]
    elif case == "outside_target":
        fs[5]["players"][0]["identity_support_ids"] = ["target-2000", "target-500"]
    elif case == "suppressed":
        obs[20]["detections"][0]["suppressed_uids"] = ["peer"]
    elif case == "missing_opponent":
        fs[20]["players"][2]["position"] = None
    elif case == "agent":
        routes["roster"][2]["agent"] = "other"
    elif case == "non_shared":
        fs[23]["players"][2]["observation_ids"] = []
    elif case == "weak_return":
        for tick in obs[31:36]:
            tick["detections"][0]["detector_score"] = 0.1
    elif case == "weak_start":
        obs[9]["detections"][0]["detector_score"] = 0.1
    elif case == "peer_gap":
        for tick in obs[10:16]:
            tick["detections"][0]["visual_team_uid"] = "B"
    elif case == "unnamed":
        fs[20]["players"][0]["observation_ids"] = ["absent"]
    elif case == "human":
        raw["frames"][14]["players"][0]["provenance"] = {"human_confirmed": True}
    elif case == "life":
        fs[14]["players"][0]["life_state"] = "dead"
    elif case == "raw_break":
        raw["frames"][14]["players"][0]["break_before"] = True
    elif case == "break":
        fs[14]["players"][0]["break_before"] = True
    elif case == "verified":
        fs[16]["players"][0]["verified_displacement"] = True
    elif case == "cut":
        raw["frames"][14]["cut"] = True
    elif case == "scope":
        src["minimap_team_uid"] = "A"
    elif case == "named":
        obs[18]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "outlying":
        obs[18]["detections"].append(
            dict(obs[9]["detections"][0], detection_id="conflict", center_plot=[50, 30])
        )
    elif case == "no_badge_or_colour":
        for tick in obs[21:27]:
            tick["detections"][-1]["visual_team_uid"] = None
    elif case == "opponent_boundary":
        fs[12]["players"][2]["break_before"] = True
    before = deepcopy(routes)
    assert not repair(raw, routes, src, surface=Floor())["applied_cells"]
    assert before == routes


def test_identity_exception_requires_explicit_reason_and_matching_reference():
    raw, routes, src = scene()
    s = ObserverIndex(raw, routes, src)
    oid = "target-2000"
    plan = dict(
        uid="target", kind="reacquired_team_estimate", attribution_only_ids=[oid]
    )
    assert not _retained_owners(s, plan, {oid})
    plan["identity_only_ids"] = [oid]
    assert not _retained_owners(s, plan, {oid})
    plan["reason"] = "mirrored_overlap"
    assert _retained_owners(s, plan, {oid})
    routes["frames"][20]["players"][1].pop("identity_support_ids")
    assert not _retained_owners(s, plan, {oid})


def test_simultaneous_change_to_identity_holder_rejects_both(monkeypatch):
    from src.vod_enrichment import trajectory_branch_paths as paths

    raw, routes, src = scene()
    s = ObserverIndex(raw, routes, src)
    before = deepcopy(routes)
    oid = "target-2000"
    plans = [
        dict(uid="target", identity_only_ids=[oid]),
        dict(uid="peer"),
    ]

    def revision(scene, plan):
        state = dict(scene.player(2000, plan["uid"]), position=[22, 31])
        if plan["uid"] == "target":
            state["rejected_observation_ids"] = [oid]
        else:
            state.pop("identity_support_ids")
        return {20: state}

    monkeypatch.setattr(paths, "_revision", revision)
    result = paths._arbitrate(s, plans)
    assert not result["applied_cells"]
    assert all(w["status"] == "conflicting_evidence" for w in result["windows"])
    assert before == routes
