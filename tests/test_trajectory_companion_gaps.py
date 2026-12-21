"""Synthetic overlapping portraits for contact-guided gap recovery."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_companion_gaps import repair
from test_trajectory_sustained import Floor, overlapping_boxes


def fixture(flanks=False, pairs=True):
    raw, route, src = overlapping_boxes()
    for i, frame in enumerate(route["frames"]):
        state = frame["players"][0]
        if 10 <= i < 30:
            if not pairs or i not in (11, 15, 18, 21, 24, 28):
                raw["observations"][i]["detections"].pop()
        elif not flanks:
            state.update(
                method="v2_last_or_next_location",
                observation_ids=[],
                position_source="prior_only",
            )
    return raw, route, src


@pytest.mark.parametrize(
    "flanks,pairs,reason",
    [(True, False, "measured_contact"), (False, True, "repeated_contact")],
)
def test_companion_fills_only_blanks_and_keeps_support(flanks, pairs, reason):
    raw, route, src = fixture(flanks, pairs)
    before, native = deepcopy(route), deepcopy(raw)
    rec = repair(raw, route, src, surface=Floor())
    assert rec["applied_cells"] == 20
    assert rec["windows"][0]["reason"] == reason
    assert raw == native
    for i, frame in enumerate(route["frames"]):
        old = before["frames"][i]
        if 10 <= i < 30:
            assert frame["players"][1:] == old["players"][1:]
            q = frame["players"][0]
            assert (
                q["break_before"] is (i == 10)
                and q["identity_status"] == "ambiguous"
                and q["position_source"] == "extrapolated"
            )
            assert q["position"] and q["observation_ids"] == []
            assert "peer" in q["identity_candidates"]
            assert any(oid.startswith("peer-") for oid in q["support_ids"])
            assert any(
                oid.startswith("target-" if flanks else "second-")
                for oid in q["support_ids"]
            )
        else:
            assert frame == old
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "isolated",
        "rejected",
        "carrier",
        "peer_cut",
        "peer_life",
        "distant",
        "named",
        "competing",
        "unobserved_peer",
        "flank_jump",
        "scoped",
        "digest",
    ],
)
def test_companion_requires_contact_and_no_conflict(case):
    raw, route, src = fixture()
    fs = route["frames"]
    if case in ("absent", "isolated"):
        for i in (11, 15, 18, 21, 24, 28):
            if case == "absent" or i != 11:
                raw["observations"][i]["detections"].pop()
    if case == "rejected":
        fs[15]["players"][0]["rejected_prior_id"] = "second-15"
    if case == "carrier":
        raw["spike_carrier_samples"] = {
            t: dict(
                video_ms=t,
                player_uid="target",
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.98,
                center=[65, 75],
                radius_percent=1,
                evidence_ids=[str(t)],
            )
            for t in (1200, 1600, 1800)
        }
    if case == "peer_cut":
        fs[16]["players"][1]["break_before"] = True
    if case == "peer_life":
        fs[17]["players"][1]["life_segment_id"] = 3
    if case == "unobserved_peer":
        fs[20]["players"][1]["position"] = None
    if case == "distant":
        fs[30]["players"][0].update(
            position=[90, 75],
            position_source="extrapolated",
            method="reacquired_team_estimate",
        )
    if case == "named":
        raw["observations"][15]["detections"][-1]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    if case == "competing":
        raw["observations"][16]["detections"].append(
            dict(
                detection_id="other",
                center_plot=[80, 90],
                detector_score=0.94,
                visual_team_uid="A",
                visual_identity_scores={"target": 0.99},
            )
        )
    if case == "flank_jump":
        fs[9]["players"][0].update(position=[85, 85], position_source="tracked")
    if case == "scoped":
        raw["minimap_team_uid"] = "A"
    if case == "digest":
        src["media_sha256"] = "mismatch"
    before = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert before == route


@pytest.mark.parametrize(
    "case",
    [
        "human",
        "death",
        "teleport",
        "missing_view",
        "verified_movement",
        "life",
        "prior_rejected",
    ],
)
def test_protected_cell_is_never_crossed(case):
    raw, route, src = fixture()
    p = route["frames"][20]["players"][0]
    if case == "human":
        p["provenance"] = {"human_confirmed": True}
    if case == "death":
        p["life_state"] = "dead"
    if case == "teleport":
        p["method"] = "native_teleport_occluded"
    if case == "missing_view":
        raw["frames"][20]["view_valid"] = False
    if case == "verified_movement":
        p["verified_displacement"] = True
    if case == "life":
        p["life_segment_id"] = 2
    if case == "prior_rejected":
        p["rejected_observation_ids"] = ["removed"]
    before = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == before


@pytest.mark.parametrize(
    "field", ["identity_support_ids", "support_ids", "native_neighbor_ids"]
)
def test_second_portrait_cannot_be_reused_by_a_different_player_across_time(field):
    raw, route, src = fixture()
    route["frames"][32]["players"][1][field] = ["second-11", "second-28"]
    original = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == original


@pytest.mark.parametrize(
    "field",
    [
        "break_before",
        "verified_displacement",
        "verified_life_return",
        "boundary_reason",
    ],
)
def test_raw_movement_boundary_protects_internal_gap(field):
    raw, route, src = fixture()
    raw["frames"][17]["players"][0][field] = True
    before = deepcopy(route)
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == before


def test_recovered_segment_renders_as_connected_without_joining_neighbors():
    from src.vod_enrichment.trajectory_route_export import _viewer_frames

    raw, route, src = fixture()
    assert repair(raw, route, src, surface=Floor())["applied_cells"] == 20
    viewer = _viewer_frames(route, [p["player_uid"] for p in route["roster"]])
    assert [fr[0][5] for fr in viewer[10:31]] == [True] + [False] * 19 + [True]


def test_synthetic_blank_breaks_do_not_hide_an_internal_speed_violation(monkeypatch):
    from src.vod_enrichment import trajectory_companion_gaps as gaps

    raw, route, src = fixture()
    before = deepcopy(route)
    monkeypatch.setattr(
        gaps, "_offset", lambda s, v, t, hints, ids: [3.5 if t == 1700 else 0, 0]
    )
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]
    assert route == before
