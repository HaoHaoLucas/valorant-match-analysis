"""Regression tests for read-only, fixed-denominator reset inspection."""

from copy import deepcopy

import pytest

from experiments.trajectory_attribution.validation import score_samples
from src.vod_enrichment.trajectory_clock import FrameIndex, RoundClock

from .cross_round_guard import inspect_crossings
from .end_reset import guard, reset_boundary
from .test_end_reset import fixture


def _delayed():
    raw, route = fixture()
    # The third portrait of one team appears two ticks after the other five.
    for i in (29, 30):
        o = raw["observations"][i]
        o["detections"] = [d for d in o["detections"] if d["detection_id"] != f"p{i}"]
    for i in range(6, 31):
        route["frames"][i]["players"][0].update(
            position=[20 + i, 40 + i],
            method="v2_bracket",
            position_source="interpolated",
            identity_status="ambiguous",
            observation_ids=[],
            support_ids=["p5", "p31"],
        )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route


def test_partial_onset_and_delayed_right_anchor_are_read_only():
    raw, route = _delayed()
    before = deepcopy((raw, route))
    assert reset_boundary(raw["observations"], ("a", "b")) is None
    invalid = inspect_crossings(raw, route, previous={})
    assert [r["video_ms"] for r in invalid] == list(range(600, 2900, 100))
    assert invalid[0] == dict(
        player_uid="p",
        video_ms=600,
        round_uid="r",
        reason="cross_round_interpolation",
        reset_ms=2900,
        left_ms=500,
        right_ms=3100,
        support_ids=["p5", "p31"],
        partial_ms=[2900, 3000],
    )
    assert (raw, route) == before
    assert inspect_crossings(raw, route, previous={}) == invalid


def test_full_confirmation_is_still_required_even_for_a_partial_start():
    raw, route = _delayed()
    raw["observations"][-2]["detections"] = []
    raw["observations"][-1]["detections"] = []
    assert not inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize("stream", ["upstream", "route", "mismatch"])
def test_reject_unmatched_provenance_or_replay_assistance(stream):
    raw, route = _delayed()
    if stream == "route":
        route["provenance"]["matched_replay_positions_used"] = True
    elif stream == "upstream":
        route["provenance"]["upstream"] = dict(
            raw["provenance"], matched_replay_positions_used=True
        )
    else:
        route["provenance"]["upstream"] = dict(raw["provenance"], source="other")
    with pytest.raises(ValueError, match="observer capture"):
        inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize("source", ["raw", "route", "early", "reset", "tick"])
def test_replay_or_native_boundary_blocks_withdrawal(source):
    raw, route = _delayed()
    if source in ("raw", "route"):
        (raw if source == "raw" else route)["frames"][14]["players"][0][
            "boundary_reason"
        ] = "jump"
    elif source == "tick":
        raw["observations"][14].update(
            broadcast_replay=True, validity=dict(broadcast_replay=False)
        )
    else:
        start = 1410 if source == "early" else 3110
        raw["broadcast_replay_intervals_ms"] = [[start, start + 10]]
    assert not inspect_crossings(raw, route, previous={})


def test_long_bracket_is_only_eligible_for_invalidation():
    raw, route = fixture()
    # Preserve the native grid while extending a gap beyond the repair limit.
    for frames in (route["frames"], raw["frames"]):
        for f in frames[6:]:
            f["video_ms"] += 8100
        extra = [dict(deepcopy(frames[6]), video_ms=t) for t in range(600, 8700, 100)]
        frames[6:6] = extra
    for o in raw["observations"][6:]:
        o["video_ms"] += 8100
    original = deepcopy(route)
    assert guard(raw, route)["windows"][0]["action"] == "protected"
    assert route == original
    cells = inspect_crossings(raw, route, previous={})
    assert [c["video_ms"] for c in cells] == list(range(600, 11000, 100))
    assert cells[0]["partial_ms"] == []
    assert route == original


def test_legacy_repair_remains_intact():
    raw, route = fixture()
    assert guard(raw, route)["windows"][0]["action"] == "stationary_overlap"
    assert not inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize(
    "change",
    [
        "partial_cut",
        "pre_cut",
        "replay",
        "invalid_confirmation",
        "displaced",
        "shared",
        "one_team",
        "old_center",
        "repeated_center",
        "missing_team",
        "post_reset_cut",
    ],
)
def test_ambiguous_transition_is_not_a_reset(change):
    raw, route = _delayed()
    obs = raw["observations"]
    if change == "partial_cut":
        obs[29]["validity"] = dict(cut=True)
    if change == "pre_cut":
        obs[28]["cut"] = True
    if change == "replay":
        obs[29]["validity"] = dict(broadcast_replay=True)
    if change == "invalid_confirmation":
        raw["frames"][32]["validity"] = dict(registration_valid=False)
    if change == "displaced":
        obs[29]["detections"][0]["center_plot"] = [30, 90]
    if change == "shared":
        obs[29]["detections"][0]["shared_uids"] = ["q", "p"]
    if change == "one_team":
        for o in obs[29:]:
            for d in o["detections"]:
                d["visual_team_uid"] = "a"
    if change == "old_center":
        obs[28]["detections"][0]["center_plot"] = [51, 90]
    if change == "repeated_center":
        for d in obs[29]["detections"]:
            if d["visual_team_uid"] == "a":
                d["center_plot"] = [51, 90]
    if change == "missing_team":
        obs[29]["detections"][0].pop("visual_team_uid")
    if change == "post_reset_cut":
        route["frames"][32]["cut"] = True
    assert not inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize("group", ["accepted", "conflicts"])
@pytest.mark.parametrize("t", [500, 1400, 3000, 3100])
def test_review_claims_protect_the_entire_bracket(group, t):
    raw, route = _delayed()
    window = dict(player_uid="p", points=[dict(video_ms=t, position=[30, 40])])
    previous = {group: [window]}
    assert not inspect_crossings(raw, route, previous=previous)
    window["player_uid"] = "q"
    assert len(inspect_crossings(raw, route, previous=previous)) == 23


@pytest.mark.parametrize(
    "evidence",
    [
        {"observation_ids": ["native"]},
        {"identity_support_ids": ["native"]},
        {"position_source": "observed"},
        {"position_source": "tracked"},
        {"identity_status": "assigned"},
    ],
)
def test_a_native_measurement_is_protected_even_when_v2_has_lost_it(evidence):
    raw, route = _delayed()
    raw["frames"][14]["players"][0].update(evidence)
    times = [r["video_ms"] for r in inspect_crossings(raw, route, previous={})]
    assert times == [t for t in range(600, 2900, 100) if t != 1400]


@pytest.mark.parametrize("original", [False, True])
@pytest.mark.parametrize(
    "fields",
    [
        {"life_state": "dead"},
        {"life_segment_id": 2},
        {"identity_conflict": True},
        {"verified_life_return": True},
        {"verified_displacement": True},
        {"provenance": {"human_confirmed": True}},
        {"break_before": True},
        {"rejected_observation_ids": ["q14"]},
    ],
)
def test_protected_intervals_are_untouched(original, fields):
    raw, route = _delayed()
    (raw if original else route)["frames"][14]["players"][0].update(fields)
    assert not inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize(
    "change",
    [
        "different_ids",
        "dead_destination",
        "active_destination",
        "native_active_destination",
        "native_unknown_origin",
        "ambiguous_claim",
        "wrong_color",
        "other_owner",
        "shared_endpoint",
        "different_center",
        "relocation",
        "pov",
        "missing_view",
        "native_cut",
        "tick_cut",
    ],
)
def test_incompatible_bracket(change):
    raw, route = _delayed()
    actor = route["frames"][14]["players"][0]
    if change == "different_ids":
        actor["support_ids"] = ["q5", "p31"]
    if change == "dead_destination":
        route["frames"][31]["players"][0]["life_state"] = "dead"
    if change == "active_destination":
        route["frames"][31]["players"][0]["life_state"] = "alive"
    if change == "native_active_destination":
        raw["frames"][31]["players"][0]["life_state"] = "alive"
    if change == "native_unknown_origin":
        raw["frames"][5]["players"][0]["life_state"] = "unknown"
    if change == "ambiguous_claim":
        actor["observation_ids"] = ["q14"]
    if change == "wrong_color":
        raw["observations"][5]["detections"][0]["visual_team_uid"] = "b"
    if change == "other_owner":
        raw["frames"][5]["players"][1]["observation_ids"] = ["p5"]
    if change == "shared_endpoint":
        raw["observations"][5]["detections"][0]["shared_uids"] = ["p", "q"]
    if change == "different_center":
        raw["observations"][5]["detections"][0]["center_plot"] = [30, 60]
    if change == "relocation":
        raw["visual_relocations"] = [
            dict(
                verified=True,
                video_ms=1600,
                previous_video_ms=900,
                asset_id="video",
                round_uid="r",
                evidence_id="move",
                player_uid="p",
            )
        ]
    if change == "pov":
        raw["observations"][14]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "p"
        }
    if change == "missing_view":
        raw["frames"][14]["view_valid"] = False
    if change == "native_cut":
        route["frames"][14]["cut"] = True
    if change == "tick_cut":
        raw["observations"][14]["cut"] = True
    assert not inspect_crossings(raw, route, previous={})


@pytest.mark.parametrize(
    "change",
    [
        "media",
        "player_map",
        "round",
        "tick",
        "claimed_round",
        "claimed_player",
        "native_roster",
        "observer",
        "duplicate_id",
        "nonfinite",
        "replay_positions",
    ],
)
def test_packet_mismatch_is_rejected(change):
    raw, route = _delayed()
    previous = {}
    if change == "media":
        raw["provenance"] = dict(media_sha256="different")
    if change == "player_map":
        for f in raw["frames"] + route["frames"] + raw["observations"]:
            f["round_uid"] = "map-r001"
    if change == "round":
        route["frames"][14]["round_uid"] = "other"
    if change == "tick":
        raw["observations"][14]["round_uid"] = "other"
    if change == "claimed_round":
        previous["round_uid"] = "other"
    if change == "claimed_player":
        previous["accepted"] = [dict(player_uid="other", points=[dict(video_ms=600)])]
    if change == "native_roster":
        raw["frames"][14]["players"][0]["player_uid"] = "other"
    if change == "observer":
        raw["minimap_team_uid"] = "a"
    if change == "duplicate_id":
        raw["observations"][14]["detections"][0]["detection_id"] = "p5"
    if change == "nonfinite":
        previous["conflicts"] = [
            dict(player_uid="p", points=[dict(video_ms=float("nan"))])
        ]
    if change == "replay_positions":
        raw["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError):
        inspect_crossings(raw, route, previous=previous)


def test_invalidation_counts_as_missing_on_the_same_frame():
    raw, route = _delayed()
    samples = [("p", t, [20, 40], [20, 40], [20, 40]) for t in (500, 1400, 3100)]
    clock = RoundClock(0, 0, 3400)
    before = list(score_samples(samples, FrameIndex(route["frames"]), clock))
    bad = {
        (r["player_uid"], r["video_ms"])
        for r in inspect_crossings(raw, route, previous={})
    }
    frames = deepcopy(route["frames"])
    for f in frames:
        for p in f["players"]:
            if (p["player_uid"], f["video_ms"]) in bad:
                p["position"] = None
    after = list(score_samples(samples, FrameIndex(frames), clock))
    assert [v["pts"] for v in before] == [v["pts"] for v in after] == [500, 1400, 3100]
    assert [v["available"] for v in before] == [1, 1, 1]
    assert [v["available"] for v in after] == [1, 0, 1]


def test_an_unrelated_player_claim_does_not_block_its_teammate():
    raw, route = _delayed()
    for i in range(6, 29):
        q = route["frames"][i]["players"][1]
        q.update(
            method="v2_bracket",
            position_source="interpolated",
            identity_status="ambiguous",
            observation_ids=[],
            support_ids=["q5", "q29"],
        )
        raw["frames"][i]["players"][1] = deepcopy(q)
        o = raw["observations"][i]
        for d in o["detections"]:
            if d["detection_id"] == f"q{i}":
                d.update(
                    detection_id=f"unassigned{i}",
                    center_plot=[36, 42],
                    visual_identity_scores={},
                )
    cells = inspect_crossings(raw, route, previous={})
    assert [(c["video_ms"], c["player_uid"]) for c in cells] == [
        (t, uid) for t in range(600, 2900, 100) for uid in ("p", "q")
    ]
    reserved = dict(accepted=[dict(player_uid="q", points=[dict(video_ms=1400)])])
    protected = inspect_crossings(raw, route, previous=reserved)
    assert protected == [c for c in cells if c["player_uid"] == "p"]
