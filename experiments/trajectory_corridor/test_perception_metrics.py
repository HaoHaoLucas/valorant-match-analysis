import pytest

from .perception_metrics import (
    association_runs, evidence, first_gap, living_time, mutual_owners, outcome, sample_state,
)


def test_native_sample_flags_and_candidate_names_are_not_legacy_defaults():
    ref = {"p": (1, 1)}
    teams = {"p": "A"}
    row = dict(view_valid=True, sampled=False, detections=[])
    assert first_gap(evidence("p", ref, teams, row)) == "unsampled"
    assert sample_state(row, False) == "invalid"
    row["sampled"] = True
    assert first_gap(evidence("p", ref, teams, row)) == "empty"
    det = dict(detection_id="x", center_plot=[1, 1], visual_team_uid="A",
               identity_candidates={"p": .7}, agent_probabilities={"omen": .98})
    row["detections"].append(det)
    native = evidence("p", ref, teams, row)
    assert first_gap(native) == "local_vote_available"
    assert native["target_score"] == .7
    det["visual_identity_scores"] = {"p": .8}
    with pytest.raises(ValueError, match="Conflicting"):
        evidence("p", ref, teams, row)
    det.pop("visual_identity_scores")
    det.pop("identity_candidates")
    assert first_gap(evidence("p", ref, teams, row)) == "no_unique_top_vote"
    for value in (False, None, 1):
        with pytest.raises(ValueError, match="sampling"):
            sample_state(dict(row, sampled=value), True)


def test_distinct_support_reassigns_a_shared_box_and_excludes_duplicate_owners():
    from .perception_metrics import distinct_support

    items = {
        "p": dict(any_ids=["a", "b"], team_ids=["a"]),
        "q": dict(any_ids=["a"], team_ids=["a"]),
        "r": dict(any_ids=["b"], team_ids=[]),
    }
    assert distinct_support({"p": items["p"], "q": items["q"]}, "any_ids") == 2
    assert distinct_support(items, "any_ids") == 2
    assert distinct_support(items, "team_ids") == 1
    assert distinct_support({}, "any_ids") == 0
    with pytest.raises(ValueError, match="criterion"):
        distinct_support(items, "position")


def test_point_metrics_abstain_on_ties_and_empty_positions():
    reference = {"a": [0, 0], "b": [2, 0], "c": [6, 0]}
    assert outcome(None, "a", reference)["missing"]
    assert not outcome(None, "a", reference)["big10"]
    assert not outcome([1, 0], "a", reference)["own3"]
    assert outcome([3, 0], "a", reference)["hit3"]
    assert outcome([4, 0], "a", reference)["follow"] is None
    assert outcome([6, 0], "a", reference)["follow"] == "c"
    assert not outcome([10, 0], "a", reference)["big10"]
    with pytest.raises(ValueError):
        outcome([float("nan"), 1], "a", reference)


def test_mutual_matching_rejects_ties_and_nonmutual_candidates():
    refs = {"p": [0, 0], "q": [4, 0]}
    assert mutual_owners({"x": [2, 0]}, refs) == {}
    assert mutual_owners({"x": [0, 1], "y": [0, -1]}, refs) == {}
    assert mutual_owners({"x": [0, 0], "y": [1, 0], "z": [4, 0]}, refs) == {"p": "x", "q": "z"}
    assert mutual_owners({"x": None, "y": [20, 0]}, refs) == {}


def test_classify_first_available_witness_and_do_not_join_votes_across_boxes():
    refs, teams = {"u": [0, 0], "p": [2, 0]}, {"u": "A", "p": "A"}

    def gap(obs):
        return first_gap(evidence("u", refs, teams, obs))

    assert gap(None) == "unsampled"
    assert gap(dict(view_valid=False, detections=[])) == "invalid"
    obs = dict(view_valid=True, detections=[])
    assert gap(obs) == "empty"
    d = dict(detection_id="d1", center_plot=[5, 0])
    obs["detections"].append(d)
    assert gap(obs) == "no_near_center"
    d["center_plot"] = [2, 0]
    assert gap(obs) == "no_near_team_vote"
    d.update(visual_team_uid="A", visual_identity_scores={"u": 1})
    assert gap(obs) == "shared_or_closer_to_peer"
    e = dict(d, detection_id="d2", center_plot=[0, 0], visual_identity_scores={"u": .4, "p": .4})
    obs["detections"].append(e)
    assert gap(obs) == "no_unique_top_vote"
    e["visual_identity_scores"]["u"] = .5
    assert gap(obs) == "local_vote_available"
    e["detection_id"] = "last-portrait:q"
    with pytest.raises(ValueError):
        sample_state(obs, True)


def _point(i):
    return dict(rid="r", uid="u", seq=i, pts=i * 990., t=i * 1000., epoch=1,
                life="alive", peers=["u", "p"], owner="u" if i == 0 else "p", follow="p")


def test_contiguous_errors_count_elapsed_time_once():
    records = [_point(i) for i in range(4)]
    result = association_runs(records)
    assert result["stats"]["comparable_edges"] == 3 and result["stats"]["switches"] == 1
    assert result["stats"]["persistent_runs"] == 1 and result["stats"]["persistent_ms"] == 2970
    assert result["runs"][0]["points"] == 4
    with pytest.raises(ValueError):
        association_runs(records + [records[-1]])


@pytest.mark.parametrize("field,value", [("epoch", None), ("epoch", 2), ("life", "dead"),
                                          ("seq", 11), ("peers", ["u"]), ("pts", 2001)])
def test_cuts_break_switches_and_runs(field, value):
    records = [_point(i) for i in range(3)]
    records[1][field] = value
    result = association_runs(records)
    assert not result["runs"] and not result["stats"].get("switches")


def test_duration_uses_continuous_known_life_and_real_pts():
    def frame(t, state="alive", position=None, valid=True):
        return dict(video_ms=t, epoch=1, valid=valid,
                    players=[dict(player_uid="u", life_state=state, position=position)])

    x = living_time([frame(0), frame(20, position=[1, 1]), frame(90), frame(100, "unknown"),
                     frame(130, "unknown"), frame(160, valid=False), frame(200), frame(400)])
    assert x["alive_ms"] == 90 and x["unlocated_ms"] == 20
    assert x["unknown_ms"] == 30 and x["excluded_frame_ms"] == 270
    with pytest.raises(ValueError):
        living_time([frame(0), frame(0)])
