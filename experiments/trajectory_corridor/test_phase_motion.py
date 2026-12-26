"""Exercise video-only guards on a shared, synthetic native timeline."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_clock import FrameIndex

from .phase_alignment import motion_support
from .test_phase_alignment import align, clock, events, frames, timer


def scene(*, uncertain=False):
    rows = frames()
    roster = [
        dict(player_uid=p["player_uid"], team_uid="A") for p in rows[0]["players"]
    ]
    for row in rows:
        row["round_uid"] = "clip-r002"
        t = row["video_ms"]
        for i, p in enumerate(row["players"]):
            p.update(
                position=[10 + t / 1000, 20 + i * 4],
                method="v2_track_assignment",
                observation_ids=[],
            )
        if uncertain:
            p = row["players"][0]
            if t == 2000:
                p.update(
                    identity_status="ambiguous",
                    position_source="tracked",
                    observation_ids=["oid"],
                )
            else:
                p.update(
                    identity_status="ambiguous",
                    position_source="interpolated",
                    method="v2_bracket",
                    support_ids=["oid", "next"],
                )
    origin = dict(matched_replay_positions_used=False)
    tick = dict(
        video_ms=2000,
        view_valid=True,
        detections=[
            dict(detection_id="oid", visual_team_uid="A", center_plot=[12, 20])
        ],
    )
    raw = dict(
        frames=deepcopy(rows), roster=roster, provenance=origin, observations=[tick]
    )
    route = dict(frames=rows, roster=deepcopy(roster), provenance=dict(upstream=origin))
    return raw, route


def run(raw, route, *, offset=60, previous=None, **kw):
    ix, base = clock(route["frames"])
    support = motion_support(ix, raw, route, previous=previous)
    # The timer midpoint may be halfway between two 20 ms frames.
    fit = timer(offset, half=10 if offset % 20 else 20)
    return align(ix, base, readings=fit, motion=support, **kw)


@pytest.mark.parametrize(
    "phase,expected",
    [(-100, 1940), (-50, 1960), (10, 2020), (50, 2060), (60, 2060), (400, 2060)],
)
def test_closer_native_phase_respects_ties_direction_and_limit(phase, expected):
    raw, route = scene()
    source = events()
    before = deepcopy((raw, route, source))
    result = run(raw, route, offset=phase, sequence=source)
    assert result.target_shift_ms == phase
    assert result.video_ms(2000) == expected
    assert result.video_ms(2001) == 2001 and result.contains(10000)
    assert (raw, route, source) == before


def test_shared_owned_witness_with_no_identity_promotion():
    raw, route = scene(uncertain=True)
    ix, base = clock(route["frames"])
    assert align(ix, base, readings=timer(60)).video_ms(2000) == 2000
    result = run(raw, route)
    assert result.video_ms(2000) == 2060
    assert result.video_ms(3000) == 3000  # stale witness
    assert route["frames"][103]["players"][0]["identity_status"] == "ambiguous"


@pytest.mark.parametrize(
    "case",
    [
        "wrong_center",
        "shared",
        "raw_owner",
        "raw_position",
        "multi",
        "wrong_round",
        "declared_replay",
    ],
)
def test_untrusted_detection_cannot_certify_an_uncertain_move(case):
    raw, route = scene(uncertain=True)
    native = raw["frames"][100]["players"][0]
    tick = raw["observations"][0]
    d = tick["detections"][0]
    if case == "wrong_center":
        d["center_plot"] = [90, 90]
    elif case == "shared":
        d["shared_uids"] = ["p-0", "p-1"]
    elif case == "raw_owner":
        native["observation_ids"] = ["different"]
    elif case == "raw_position":
        native["position"] = [20, 20]
    elif case == "multi":
        route["frames"][100]["players"][0]["observation_ids"].append("other")
    elif case == "wrong_round":
        tick["round_uid"] = "clip-r001"
        with pytest.raises(ValueError, match="observation round"):
            run(raw, route)
        return
    else:
        raw["broadcast_replay_intervals_ms"] = [[2007, 2012]]
    assert run(raw, route).video_ms(2000) == 2000


@pytest.mark.parametrize(
    "missing",
    [
        "absent",
        "duplicate",
        "taken_raw",
        "taken_route",
        "team",
        "excluded",
        "previous",
        "silent",
        "speed",
        "other_actor",
        "candidate",
        "unrelated",
        "bad_position",
        "all_uncertain",
    ],
)
def test_no_extension_without_local_consistent_support(missing):
    raw, route = scene(uncertain=True)
    frame = route["frames"][101]
    p = frame["players"][0]
    tick = raw["observations"][0]
    if missing == "absent":
        tick["detections"] = []
    elif missing == "duplicate":
        tick["detections"] *= 2
    elif missing in ("taken_raw", "taken_route"):
        other = raw if missing == "taken_raw" else route
        other["frames"][100]["players"][1]["observation_ids"] = ["oid"]
    elif missing == "team":
        tick["detections"][0]["visual_team_uid"] = "B"
    elif missing == "excluded":
        tick["detections"][0]["suppressed_uids"] = ["p-0"]
    elif missing == "previous":
        p.update(method="v2_last_or_next_location", position_source="prior_only")
    elif missing == "silent":
        p.update(identity_status="unassigned")
    elif missing == "speed":
        p["position"] = [18, 20]
    elif missing == "other_actor":
        frame["players"][-1]["position"] = [50, 20]
    elif missing == "candidate":
        p["identity_candidates"] = ["p-1"]
    elif missing == "unrelated":
        p["support_ids"] = ["other"]
    elif missing == "bad_position":
        p["position"] = [float("nan"), 3]
    elif missing == "all_uncertain":
        for q in frame["players"]:
            q.update(identity_status="ambiguous", position=[12, q["position"][1]])
    assert run(raw, route).video_ms(2000) == 2000


@pytest.mark.parametrize("source", ["raw", "route", "tick"])
@pytest.mark.parametrize(
    "flags",
    [
        dict(view_valid=False),
        dict(cut=True),
        dict(validity=dict(cut=True)),
        dict(broadcast_replay=True, validity=dict(broadcast_replay=False)),
        dict(clock_span_kind="replay", validity=dict(clock_span_kind="live")),
        dict(layout_valid=False),
        dict(registration_valid=False),
    ],
)
def test_bad_frame_in_either_timeline_stops_the_whole_clock(source, flags):
    raw, route = scene()
    if source == "tick":
        raw["observations"].append(
            dict(video_ms=2010, detections=[], **dict({"view_valid": True}, **flags))
        )
    else:
        (raw if source == "raw" else route)["frames"][101].update(flags)
    assert run(raw, route).video_ms(2000) == 2000


@pytest.mark.parametrize("stream", ["raw", "route"])
@pytest.mark.parametrize(
    "flag",
    [
        dict(break_before=True),
        dict(boundary_reason="jump"),
        dict(life_state="dead"),
        dict(life_segment_id=1),
        dict(verified_life_return=True),
        dict(identity_conflict=True),
        dict(provenance=dict(human_confirmed=True)),
        dict(rejected_observation_ids=["x"]),
    ],
)
def test_other_players_boundaries_and_reservations(stream, flag):
    raw, route = scene()
    (raw if stream == "raw" else route)["frames"][101]["players"][-1].update(flag)
    assert run(raw, route).video_ms(2000) == 2000


def test_review_and_additional_protected_pts_accumulate():
    raw, route = scene()
    review = dict(
        accepted=[dict(points=[dict(video_ms=2020)])],
        invalidated_positions=[dict(video_ms=3020)],
    )
    result = run(raw, route, previous=review, protected_pts=[4020])
    assert [result.video_ms(t) for t in (2000, 3000, 4000, 5000)] == [
        2000,
        3000,
        4000,
        5060,
    ]


@pytest.mark.parametrize("field", ["visual_relocations", "possible_visual_relocations"])
def test_never_shift_through_the_interval_of_a_reported_jump(field):
    raw, route = scene()
    raw[field] = [dict(previous_video_ms=1975, video_ms=2045)]
    assert run(raw, route).video_ms(2000) == 2000


def test_dense_ticks_and_empty_positions_do_not_gain_coverage():
    raw, route = scene()
    source = events() + [dict(type="snapshot", t=2050, actorId=0)]
    for row in route["frames"]:
        if row["video_ms"] == 3020:
            row["players"][0].update(position=None, position_source=None)
    result = run(raw, route, sequence=source)
    assert result.video_ms(2000) == 2000 and result.video_ms(2050) == 2050
    assert result.video_ms(3000) == 3000


def test_hold_only_an_unchanged_uncertain_position():
    raw, route = scene()
    for row in route["frames"]:
        row["players"][0].update(
            identity_status="ambiguous",
            position_source="prior_only",
            method="v2_last_or_next_location",
            position=[10, 30],
        )
    assert run(raw, route).video_ms(2000) == 2060
    route["frames"][101]["players"][0]["position"] = [10.05, 30]
    assert run(raw, route).video_ms(2000) == 2000


def test_reject_different_index_even_on_identical_clock():
    raw, route = scene()
    original = FrameIndex(route["frames"])
    ix, base = clock(deepcopy(route["frames"]))
    with pytest.raises(ValueError, match="original route"):
        motion_support(ix, raw, route)
    support = motion_support(original, raw, route)
    with pytest.raises(ValueError, match="original frame"):
        align(ix, base, readings=timer(), motion=support)


def test_reject_explicit_replay_assistance_on_solved_route():
    raw, route = scene()
    route["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="Unmatched phase capture"):
        run(raw, route)


@pytest.mark.parametrize("change", ["roster", "duplicate", "actor", "missing"])
def test_reject_inconsistent_roster(change):
    raw, route = scene()
    if change == "roster":
        route["roster"][0]["team_uid"] = "B"
    elif change == "duplicate":
        raw["roster"].append(raw["roster"][0])
    elif change == "actor":
        raw["frames"][100]["players"][0]["player_uid"] = "new"
    else:
        route["frames"][100]["players"].pop()
    with pytest.raises(ValueError, match="roster"):
        run(raw, route)
