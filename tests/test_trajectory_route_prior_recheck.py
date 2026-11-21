from copy import deepcopy
import math

import pytest

from src.vod_enrichment import trajectory_route_prior_recheck as repair
from src.vod_enrichment.trajectory_routes import SPEED


def scene(opening=False, shared=False):
    frames, samples = [], []
    for i in range(31):
        observed = i == 30 or (not opening and i == 0)
        x = 24 if observed else 50 if opening else 24 + min(26, 1.7 * i, 1.7 * (30 - i))
        p = dict(
            player_uid="u",
            life_state="alive",
            position=[x, 30],
            identity_status="assigned" if observed else "ambiguous",
            position_source="observed" if observed else "prior_only",
            observation_ids=[f"icon-{i}"] if observed else [],
        )
        if shared and 9 <= i <= 19:
            p.update(position_source="group_shared", method="supported_shared_passage")
        frames.append(dict(round_uid="test", video_ms=100 * i, view_valid=True, players=[p]))
        samples.append(
            dict(video_ms=100 * i, detections=[dict(id=f"icon-{i}", color="red", position=[24, 30])])
        )
    return dict(frames=frames, roster=[dict(player_uid="u", team_uid="team")]), dict(
        frames=samples, team_colors={"red": "team", "teal": "other"}
    )


SOURCE = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16)


@pytest.mark.parametrize("opening,shared", [(False, False), (True, False), (False, True)])
def test_named_endpoints_support_only_an_ambiguous_positional_prior(opening, shared):
    routes, centers = scene(opening, shared)
    before = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    states = [f["players"][0] for f in routes["frames"]]
    p = states[15]
    assert p["position"] == [24, 30] and p["method"] == "team_cluster_visual_prior"
    assert p["identity_status"] == "ambiguous" and p["position_source"] == "prior_only"
    assert p["observation_ids"] == [] and p["group_evidence_ids"]
    assert all(s["source"] == "observed" and s["observation_ids"] for s in p["support"])
    assert states[-1] == before["frames"][-1]["players"][0]
    if not opening:
        assert states[0] == before["frames"][0]["players"][0]
    recovered = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == recovered
    assert all(
        math.dist(a["position"], b["position"]) <= SPEED * 100 + 1.0e-7
        for a, b in zip(states, states[1:])
    )


@pytest.mark.parametrize(
    "conflict",
    ["fork", "wrong_team", "no_named", "death", "cut", "human", "displacement", "unsupported"],
)
def test_conflicting_or_missing_evidence_preserves_the_estimate(conflict):
    routes, centers = scene()
    for f, row in zip(routes["frames"], centers["frames"]):
        i = round(f["video_ms"] / 100)
        p = f["players"][0]
        if conflict == "wrong_team":
            row["detections"][0]["color"] = "teal"
        if conflict == "no_named" and p["position_source"] == "observed":
            p["position_source"] = "tracked"
        if conflict == "human":
            p["provenance"] = {"human_confirmed": True}
        if conflict == "unsupported" and 5 <= i <= 25:
            row["detections"] = []
        if conflict == "fork" and i in (1, 29):
            row["detections"] = []
        if conflict == "fork" and i in (2, 28):
            row["detections"] = [
                dict(id=f"branch-{j}", color="red", position=[24 + j, 30]) for j in (-3, 3)
            ]
        if i == 15:
            if conflict == "death":
                p.update(life_state="dead", position=None)
            if conflict == "cut":
                f["view_valid"] = False
            if conflict == "displacement":
                p["verified_displacement"] = {"verified": True}
    original = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == original


def test_small_deviations_do_not_trigger_and_direct_readings_are_preserved():
    routes, centers = scene()
    for f in routes["frames"]:
        p = f["players"][0]
        if p["position_source"] == "prior_only":
            p["position"] = [26, 30]
    original = deepcopy(routes)
    repair.apply(routes, SOURCE, centers)
    assert routes == original


def test_backward_prior_restarts_at_a_missing_sample_inside_valid_video():
    routes, centers = scene(opening=True)
    missing = routes["frames"][5]["players"][0]
    missing.update(position=None, position_source=None)
    untouched = deepcopy(routes["frames"][:6])
    repair.apply(routes, SOURCE, centers)
    assert routes["frames"][:6] == untouched
    state = routes["frames"][20]["players"][0]
    assert state["position"] == [24, 30]
    assert state["identity_status"] == "ambiguous" and not state["observation_ids"]


def test_opening_trace_can_follow_shared_frames_to_an_identified_player():
    routes, centers = scene(opening=True, shared=True)
    frames = routes["frames"]
    for i in range(9, 20):
        p = frames[i]["players"][0]
        p.update(position=[24, 30], group_id="overlap", identity_candidates=["u", "v"])
    # Make the first endpoint a shared detection, and allow enough travel time
    # to return to the next unchanged position.
    for i in range(9):
        frames[i]["players"][0].update(position=[34, 30], identity_candidates=["u", "v"])
    fixed = deepcopy(frames[9:20])
    repair.apply(routes, SOURCE, centers)
    p = frames[0]["players"][0]
    assert p["position"] == [24, 30] and p["method"] == "crowd_opening_prior"
    assert p["identity_status"] == "ambiguous" and p["identity_candidates"] == ["u", "v"]
    assert not p["observation_ids"] and p["group_evidence_ids"]
    assert frames[9:20] == fixed


@pytest.mark.parametrize("conflict", ["", "outline", "life", "displacement", "enemy", "human"])
def test_unknown_color_after_cut_needs_matching_traces_and_continuous_minimap(monkeypatch, conflict):
    routes, centers = scene(opening=True)
    frames = routes["frames"]
    for i, f in enumerate(frames):
        p = f["players"][0]
        p.update(life_segment_id=None, identity_candidates=["u", "v"])
        if i <= 2:
            p.update(
                position=[24, 30],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"icon-{i}"],
                life_segment_id="before",
            )
        if i == 3:
            f.update(view_valid=False, validity={"cut": True})
            p.update(position=None, position_source=None, break_before=True)
        if 4 <= i <= 11:
            centers["frames"][i]["detections"][0]["color"] = "teal" if conflict == "enemy" else None
        if i == 4:
            p["break_before"] = True
        if i == 12 and conflict == "life":
            p["life_segment_id"] = "after"
        if i == 8 and conflict == "displacement":
            p["verified_displacement"] = {"verified": True}
        if i == 6 and conflict == "human":
            p["provenance"] = {"human_confirmed": True}
    if conflict == "enemy":
        # A known opponent is ineligible even when another sufficient run of
        # team readings resumes later. The dropout is longer than a trace step.
        for i in range(12, 17):
            centers["frames"][i]["detections"][0]["color"] = "teal"
    monkeypatch.setattr(repair, "_visible_cuts", lambda *a: set() if conflict == "outline" else {3})
    old = deepcopy(frames)
    repair.apply(routes, SOURCE, centers)
    assert frames[:4] == old[:4]
    p = frames[7]["players"][0]
    if conflict:
        assert p == old[7]["players"][0]
    else:
        assert p["position"] == [24, 30] and p["position_source"] == "prior_only"
        assert p["uncolored_evidence_ids"] and p["identity_status"] == "ambiguous"
        assert p["support"][0]["observation_ids"] and p["support"][-1]["observation_ids"]
        assert not p["observation_ids"] and frames[4]["players"][0]["break_before"]
        replay = deepcopy(routes)
        repair.apply(routes, SOURCE, centers)
        assert routes == replay


@pytest.mark.parametrize("conflict", ["", "missing_anchor", "sparse", "other_team", "human"])
def test_short_interior_excursion_requires_matching_detector_measurements(conflict):
    routes, centers = scene()
    frames = routes["frames"]
    for i in range(1, 30):
        p = frames[i]["players"][0]
        p.update(position=[24 + min(i, 30 - i, 6), 30], identity_candidates=["u", "v"])
        if conflict == "human" and i == 15:
            p["provenance"] = {"human_confirmed": True}
        if conflict == "other_team":
            centers["frames"][i]["detections"][0]["color"] = "teal"
        if conflict == "sparse" and i % 4:
            centers["frames"][i]["detections"] = []
    if conflict == "missing_anchor":
        frames[-1]["players"][0]["observation_ids"] = []
    original = deepcopy(frames)
    repair.apply(routes, SOURCE, centers)
    p = frames[15]["players"][0]
    if conflict:
        assert p == original[15]["players"][0]
    else:
        assert p["method"] == "crowd_consensus_prior" and p["position"] == [24, 30]
        assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
        assert len(p["support"]) == 2 and p["group_evidence_ids"]
        assert frames[0] == original[0] and frames[-1] == original[-1]


@pytest.mark.parametrize("case", ["confirmed", "competing", "dead", "few_roots"])
def test_companion_must_independently_accompany_both_ends(case):
    routes, _ = scene(shared=True)
    seq = [f["players"][0] for f in routes["frames"]]
    times = [f["video_ms"] for f in routes["frames"]]
    peer = [
        dict(
            player_uid="peer",
            life_state="alive",
            position=[24, 30],
            position_source="observed",
            identity_status="assigned",
            observation_ids=[f"peer-{i}"],
        )
        for i in range(len(times))
    ]
    if case == "dead":
        peer[15]["life_state"] = "dead"
    before = deepcopy(seq)
    roots = [1, 29] if case == "few_roots" else list(range(1, 30))
    others = [(peer, roots)]
    if case == "competing":
        others.append(([dict(s, player_uid="other") for s in peer], roots))
    repair._companion_consensus(seq, times, 0, 30, others, "team", 4, None)
    if case != "confirmed":
        assert seq == before
        return
    assert seq[15]["position"] == [24, 30]
    assert seq[15]["method"] == "companion_region_prior" and seq[15]["identity_status"] == "ambiguous"
    assert seq[15]["identity_candidates"] == ["peer", "u"]
    assert seq[15]["support"][0]["companion_uid"] == "peer"
    assert seq[0] == before[0] and seq[-1] == before[-1]

@pytest.mark.parametrize("case", ["compact", "one_icon", "duplicate", "distant"])
def test_compact_opening_requires_distinct_nearby_teammates(case):
    routes, _ = scene(opening=True)
    seq = [f["players"][0] for f in routes["frames"]]
    seq[0]["method"] = "one_sided_visual_prior"
    times = [f["video_ms"] for f in routes["frames"]]
    readings = []
    for i in range(30):
        detections = [("team", [24, 30], f"first-{i}")]
        if case != "one_icon":
            x = {"compact": 26, "duplicate": 24, "distant": 65}[case]
            detections.append(("team", [x, 30], f"second-{i}"))
        readings.append((i, detections))
    before = deepcopy(seq)
    repair._compact_opening(seq, times, 30, readings, list(range(30)), "team", 4, None)
    if case == "compact":
        assert seq[5]["method"] == "compact_team_opening_prior"
        assert seq[5]["identity_status"] == "ambiguous" and seq[30] == before[30]
    else:
        assert seq == before
