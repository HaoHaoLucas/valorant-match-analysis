"""Contracts for position-only additions to an immutable native review."""

from copy import deepcopy
from itertools import pairwise, product

import pytest

from .track_arbitration import extend_tracks, reconcile_priors


def scene(xs=(20,) * 6, times=range(0, 240, 40)):
    roster = [dict(player_uid=uid, team_uid="A") for uid in ("u", "v")]
    frames = []
    for t, x in zip(times, xs, strict=True):
        players = [
            dict(
                player_uid=uid,
                position=[value, 40] if value is not None else None,
                position_source="prior_only" if value is not None else None,
                identity_status="ambiguous" if value is not None else "unassigned",
                observation_ids=[],
                life_state="alive",
                life_segment_id=1,
                break_before=value is None,
            )
            for uid, value in (("u", x), ("v", 60))
        ]
        frames.append(
            dict(round_uid="m-r001", video_ms=t, view_valid=True, players=players)
        )
    origin = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        map_uid="m", frames=frames, roster=roster, observations=[], provenance=origin
    )
    route = deepcopy(dict(raw, provenance=dict(upstream=origin)))
    return raw, route, dict(accepted=[], conflicts=[], invalidated_positions=[])


def track(*points, uid="u", rule="estimate"):
    return dict(
        player_uid=uid,
        rule=rule,
        points=[dict(video_ms=t, position=[x, 40]) for t, x in points],
    )


def slots(windows):
    return [
        (w["player_uid"], p["video_ms"], tuple(p["position"]))
        for w in windows
        for p in w["points"]
    ]


def test_only_reserved_player_times_are_withheld_and_prior_metadata_survives():
    raw, route, previous = scene()
    previous["accepted"] = [track((80, 21), rule="reviewed")]
    previous["conflicts"] = [track((80, 19), rule="other")]
    previous["invalidated_positions"] = [dict(player_uid="u", video_ms=160)]
    proposals = [
        track((40, 21), (80, 20.5), (120, 21), (160, 22)),
        track((80, 61), uid="v"),
    ]
    saved = deepcopy((raw, route, previous, proposals))
    result = extend_tracks(raw, route, previous, proposals)
    assert (raw, route, previous, proposals) == saved
    assert result["invalidated_positions"] == previous["invalidated_positions"]
    for field in ("accepted", "conflicts"):
        assert result[field][:1] == previous[field]
    assert sorted(slots(result["accepted"][1:])) == [
        ("u", 40, (21, 40)),
        ("u", 120, (21, 40)),
        ("v", 80, (61, 40)),
    ]
    assert sorted(slots(result["conflicts"][1:])) == slots(
        [track((80, 20.5), (160, 22))]
    )


def test_duplicate_votes_cannot_break_a_disagreement_or_discard_its_neighbors():
    raw, route, previous = scene()
    a = track((40, 21), (80, 21), (120, 21))
    b = track((80, 19), rule="other")
    c = track((40, 21), (80, 21), rule="repeat")
    for order in ([a, b, c], [c, b, a], [b, a, c]):
        result = extend_tracks(raw, route, previous, order)
        assert sorted(slots(result["accepted"])) == slots([track((40, 21), (120, 21))])


def test_missing_baseline_does_not_hide_jump_from_previous_fill():
    raw, route, previous = scene((20, None, None, 21, 21, 20))
    previous["accepted"] = [track((40, 19), rule="fill")]
    result = extend_tracks(raw, route, previous, [track((80, 23), (120, 22))])
    assert ("u", 80, (23, 40)) in slots(result["conflicts"])
    assert slots(result["accepted"]) == slots([track((40, 19), (120, 22))])


@pytest.mark.parametrize("veto", ["dead", "reviewed", "observed", "raw_only", "replay"])
def test_ineligible_native_point_is_withheld_without_rejecting_the_batch(veto):
    raw, route, previous = scene()
    for capture in (raw, route):
        player = capture["frames"][1]["players"][0]
        if veto == "dead":
            player.update(life_state="dead", position=None)
        elif veto == "reviewed":
            player.update(provenance=dict(human_confirmed=True))
        elif veto == "observed" or (veto == "raw_only" and capture is raw):
            player.update(
                position_source="observed",
                identity_status="assigned",
                observation_ids=["a"],
            )
    if veto == "replay":
        raw["broadcast_replay_intervals_ms"] = [[39, 41]]
    result = extend_tracks(
        raw, route, previous, [track((40, 21)), track((160, 61), uid="v")]
    )
    assert slots(result["accepted"]) == [("v", 160, (61, 40))]
    assert slots(result["conflicts"]) == [("u", 40, (21, 40))]


@pytest.mark.parametrize(
    "issue", ["replaced", "other_player", "next_life", "next_round"]
)
def test_anchor_must_survive_in_the_same_player_life_and_round(issue):
    raw, route, previous = scene()
    for capture in (raw, route):
        capture["frames"][1]["players"][0].update(
            position_source="observed",
            identity_status="assigned",
            observation_ids=["a"],
        )
    addition = track((80, 21))
    addition["points"][0]["anchor_ms"] = [40]
    assert slots(extend_tracks(raw, route, previous, [addition])["accepted"]) == slots(
        [addition]
    )
    if issue == "replaced":
        previous["accepted"] = [track((40, 20.5), rule="reviewed")]
    elif issue == "other_player":
        addition.update(player_uid="v")
        addition["points"][0]["position"] = [61, 40]
    else:
        for capture in (raw, route):
            for frame in capture["frames"][2:]:
                if issue == "next_life":
                    frame["players"][0]["life_segment_id"] = 2
                else:
                    frame["round_uid"] = "m-r002"
    result = extend_tracks(raw, route, previous, [addition])
    assert result["accepted"] == previous["accepted"]
    assert slots(result["conflicts"]) == slots([addition])


def _anchored_scene():
    raw, route, previous = scene()
    route["frames"][0]["players"][0].update(
        position_source="tracked", observation_ids=["a", "b"], identity_status="assigned"
    )
    raw["observations"] = [
        dict(video_ms=0, view_valid=True, detections=[dict(detection_id=k) for k in ("a", "b")])
    ]
    estimate = track((80, 21), (120, 21))
    estimate["points"][0]["anchor_ms"] = [0]
    return raw, route, previous, [estimate]


@pytest.mark.parametrize("restriction", [
    dict(visual_team_uid="B"),
    dict(native_arc_evidence=dict(team_uid="B")),
    dict(named_pov_evidence=dict(player_uid="v")),
    dict(suppressed_uids=["u"]),
    dict(shared_uids=["v"]),
    dict(pov_uids=["v"]),
])
def test_one_denied_detection_vetoes_only_dependent_points(restriction):
    raw, route, previous, tracks = _anchored_scene()
    raw["observations"][0]["detections"][1].update(restriction)
    saved = deepcopy((raw, route, previous, tracks))
    result = extend_tracks(raw, route, previous, tracks)
    assert (raw, route, previous, tracks) == saved
    assert result["pointwise"] == {"unavailable_anchor": 1, "accepted": 1}
    assert slots(result["accepted"]) == slots([track((120, 21))])


@pytest.mark.parametrize("owner", ["raw", "route"])
@pytest.mark.parametrize("source", ["observed", "tracked", "group_shared"])
def test_only_another_direct_owner_blocks_the_original_anchor(owner, source):
    raw, route, previous, tracks = _anchored_scene()
    other = (raw if owner == "raw" else route)["frames"][0]["players"][1]
    other.update(position_source=source, observation_ids=["a"], identity_status="assigned")
    result = extend_tracks(raw, route, previous, tracks)
    if source == "group_shared":
        assert result["pointwise"] == {"accepted": 2}
    else:
        assert result["pointwise"] == {"unavailable_anchor": 1, "accepted": 1}
    other["observation_ids"] = ["unrelated"]
    assert extend_tracks(raw, route, previous, tracks)["pointwise"] == {"accepted": 2}


def test_reused_or_wrong_time_detection_cannot_be_treated_as_absent():
    raw, route, previous, tracks = _anchored_scene()
    tick = raw["observations"][0]
    raw["observations"].append(dict(tick, video_ms=40))
    for _ in range(2):
        assert extend_tracks(raw, route, previous, tracks)["pointwise"]["unavailable_anchor"] == 1
        raw["observations"].pop(0)
    assert extend_tracks(raw, route, previous, tracks)["pointwise"] == {"accepted": 2}


@pytest.mark.parametrize(
    "points",
    [
        [(41, 21)],
        [(40, 21), (40, 21)],
        [(40, 101)],
        [(40, True)],
        [(40, float("nan"))],
    ],
)
def test_malformed_native_track_is_rejected(points):
    with pytest.raises(ValueError):
        extend_tracks(*scene(), [track(*points)])


@pytest.mark.parametrize("field", ["life_state", "observation_ids", "identity_status"])
def test_position_estimates_cannot_reassign_detection_or_life(field):
    proposal = track((40, 21))
    proposal["points"][0][field] = "override"
    with pytest.raises(ValueError):
        extend_tracks(*scene(), [proposal])


@pytest.mark.parametrize(
    "problem",
    [
        "shared",
        "unlinked",
        "relocated",
        "disputed",
        "vetoed",
        "detector_cut",
        "raw_life",
    ],
)
def test_direct_support_cannot_cross_a_veto_or_inherit_shared_evidence(problem):
    raw, route, previous = scene()
    anchor = route["frames"][0]["players"][0]
    anchor.update(position_source="tracked", observation_ids=["a"])
    proposal = track((80, 21))
    proposal["points"][0]["anchor_ms"] = [0]
    assert slots(extend_tracks(raw, route, previous, [proposal])["accepted"])
    middle = raw["frames"][1]["players"][0]
    if problem == "shared":
        anchor["position_source"] = "group_shared"
    elif problem == "unlinked":
        anchor["observation_ids"] = []
    elif problem == "relocated":
        middle["verified_displacement"] = True
    elif problem == "disputed":
        anchor["identity_conflict"] = True
    elif problem == "vetoed":
        raw["frames"][0]["players"][0]["rejected_observation_ids"] = ["a"]
    elif problem == "detector_cut":
        raw["observations"] = [dict(video_ms=40, view_valid=True, cut=True)]
    else:
        middle["life_segment_id"] = 2
    result = extend_tracks(raw, route, previous, [proposal])
    assert not result["accepted"]
    assert result["pointwise"] == {"unavailable_anchor": 1}


def test_short_paths_match_exhaustive_feasible_subsets():
    times = (0, 30, 100, 125, 185)
    for base in ((20, 20, 22, 24, 24), (20, 24, 24, 24, 24)):
        raw, route, previous = scene(base, times)
        limits = [
            max(abs(base[i + 1] - base[i]), 2 + 0.018 * (end - start))
            for i, (start, end) in enumerate(pairwise(times))
        ]
        for options in product((18, 21, 23, 25), repeat=3):
            proposal = track(*zip(times[1:-1], options, strict=True))
            feasible = []
            for mask in product((False, True), repeat=3):
                path = list(base)
                for i, keep in enumerate(mask, 1):
                    if keep:
                        path[i] = options[i - 1]
                if all(
                    abs(a - b) <= limit
                    for (a, b), limit in zip(pairwise(path), limits, strict=True)
                ):
                    feasible.append(
                        [
                            pt
                            for pt, keep in zip(slots([proposal]), mask, strict=True)
                            if keep
                        ]
                    )
            chosen = sorted(
                slots(extend_tracks(raw, route, previous, [proposal])["accepted"])
            )
            assert chosen in feasible and len(chosen) == max(map(len, feasible)), (
                base,
                options,
            )


def test_only_sufficiently_bracketed_unbound_priors_can_be_withheld():
    raw, route, previous = scene((20, None, 23.5, 23.5, 23.5, 23.5))
    previous["accepted"] = [track((40, 20))]
    saved = deepcopy(previous)
    result = reconcile_priors(raw, route, previous)
    assert result["invalidated_positions"] == [
        dict(player_uid="u", video_ms=t, reason="incompatible_prior") for t in (80, 120)
    ]
    assert result["review_joins"] == [
        dict(player_uid="u", left_ms=40, right_ms=80, disposition="withheld_prior")
    ]
    assert result["accepted"] == previous["accepted"] and previous == saved
    assert result["conflicts"] == []


@pytest.mark.parametrize(
    "reason", ["observed", "human", "assigned", "reserved", "no_right", "too_far"]
)
def test_joint_review_preserves_unverifiable_edges_and_records_the_issue(reason):
    raw, route, previous = scene((20, None, 23, 23, 23, 23))
    previous["accepted"] = [track((40, 20))]
    player = route["frames"][2]["players"][0]
    if reason == "observed":
        raw["frames"][2]["players"][0]["position_source"] = "observed"
    elif reason == "human":
        player["provenance"] = dict(human_confirmed=True)
    elif reason == "assigned":
        player["identity_status"] = "assigned"
    elif reason == "reserved":
        previous["accepted"].append(track((80, 23)))
    elif reason == "no_right":
        for f in route["frames"][3:]:
            f["players"][0]["position"] = None
    else:
        for capture in (raw, route):
            for i, f in enumerate(capture["frames"][2:]):
                f["video_ms"] = 80 + i * 140
        for f in route["frames"][2:]:
            f["players"][0]["position"] = [75, 40]
    result = reconcile_priors(raw, route, previous)
    assert result["invalidated_positions"] == []
    assert result["review_joins"] == [
        dict(player_uid="u", left_ms=40, right_ms=80, disposition="unresolved")
    ]


def test_review_does_not_change_preexisting_jumps_or_cross_a_life_event():
    raw, route, previous = scene((20, 20, 30, 30, 30, 30))
    previous["accepted"] = [track((40, 20))]
    assert not reconcile_priors(raw, route, previous)["review_joins"]
    previous["accepted"] = [track((40, 19))]
    raw["frames"][2]["players"][0]["verified_life_return"] = True
    assert not reconcile_priors(raw, route, previous)["review_joins"]


def test_one_unresolved_join_does_not_hide_a_separate_bounded_prior():
    raw, route, previous = scene((20, None, None, 43, 43, 43))
    previous["accepted"] = [track((40, 20), (80, 40))]
    result = reconcile_priors(raw, route, previous)
    assert [j["disposition"] for j in result["review_joins"]] == [
        "unresolved",
        "withheld_prior",
    ]
    assert [p["video_ms"] for p in result["invalidated_positions"]] == [120]
