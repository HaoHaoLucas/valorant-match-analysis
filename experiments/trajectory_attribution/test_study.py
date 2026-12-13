import gzip
import json
import pytest

from experiments.trajectory_attribution.audit import (
    diagnose,
    inspect_point,
    inspect_support,
    ownership,
    remaining,
)
from experiments.trajectory_attribution.validation import (
    align,
    check_source,
    compare,
    segment,
)


def test_cross_series_rejects_replaced_sources_and_frame_grids():
    source = dict(media_sha256="frozen", matched_replay_positions_used=False)
    f = dict(video_ms=1200, round_uid="262-m1-r003", view_valid=True)
    raw = dict(map_uid="262-m1", provenance=source, frames=[f], roster=[])
    route = dict(raw, provenance=dict(upstream=source))
    context = dict(source=dict(intervals={"3": [1000, 2000]}))
    freeze = dict(
        new_windows_262_m1_seconds={"3": [1, 2]},
        source_hashes={"262-full.mp4": "frozen"},
    )
    check_source(raw, route, context, f["round_uid"], freeze)
    with pytest.raises(ValueError, match="sampling grid"):
        check_source(
            raw,
            dict(route, frames=[dict(f, video_ms=1500)]),
            context,
            f["round_uid"],
            freeze,
        )
    with pytest.raises(ValueError, match="holdout"):
        check_source(
            raw,
            route,
            context,
            f["round_uid"],
            dict(freeze, source_hashes={"262-full.mp4": "changed"}),
        )
    with pytest.raises(ValueError, match="source"):
        check_source(
            raw,
            dict(route, provenance=dict(upstream={})),
            context,
            f["round_uid"],
            freeze,
        )


def test_assisted_endpoints_and_alignment_limits():
    e = dict(
        same_anchor=True,
        endpoint_error=10,
        probe={"stage": "crowd"},
        support_stage="track_overrides_visual",
    )
    assert diagnose([e], []) == "anchor:crowd"
    assert ownership([e]) == "track_overrides_visual"
    assert (
        ownership([dict(e, endpoint_error=1), dict(same_anchor=True)])
        == "unverified_endpoint"
    )
    assert ownership([dict(e, same_anchor=False)]) == "unmatched_anchor"
    assert ownership([dict(e, endpoint_error=2)]) == "motion_only"
    assert (
        inspect_support({"visual_identity_scores": {"a": 0.7, "b": 0.3}}, "b", "b")[
            "support_stage"
        ]
        == "track_overrides_visual"
    )
    assert (
        inspect_support({"visual_identity_scores": {"a": 0.7, "b": 0.7}}, "b", "b")[
            "support_stage"
        ]
        == "track_without_unique_vote"
    )
    assert (
        inspect_support({"visual_identity_scores": {"b": 0.01}}, "b", "a")[
            "support_stage"
        ]
        == "ownership_changed"
    )


def test_expires_only_one_sided_full_observer_holds(tmp_path):
    ledger = tmp_path / "samples.gz"
    row = dict(
        residual=12,
        key="r1",
        method="v2_last_or_next_location",
        ends=[[0]],
        scope=None,
        pts=5001,
        pid="u",
        ids=["x"],
        source="prior_only",
    )
    with gzip.open(ledger, "wt") as stream:
        for case in [
            row,
            dict(row, scope="team"),
            dict(row, pts=5000),
            dict(row, method="v2_bracket"),
            dict(row, residual=10, pts=0),
        ]:
            stream.write(json.dumps(case) + "\n")
    assert len(remaining(ledger)["r1"]["u", ("x",)]) == 3


def test_ambiguous_references_do_not_certify_identity():
    det = dict(
        detection_id="d",
        center_plot=[20, 20],
        visual_identity_scores={"b": 0.7, "a": 0.1},
    )
    args = (
        0,
        [20, 20],
        "a",
        "red",
        [0],
        {0: dict(view_valid=True, detections=[det])},
        {"d": (7, {"a": 0.1}, "a", ())},
        {0: {"a": True}},
    )
    assert inspect_point(*args, isolated=False)["stage"] == "crowd"
    assert inspect_point(*args, isolated=True)["stage"] == "owned"


def test_duplicate_deaths_and_outlier_do_not_extend_time_range():
    events = [
        dict(type="kill", targetId=i, t=t) for i, t in enumerate([100, 200, 400, 500])
    ]
    feed = [
        dict(player_uid=f"map-{i}", video_ms=t)
        for i, t in enumerate([1100, 1200, 1400, 4500])
    ]
    assert align(events, feed)["last"] == 400
    assert align(events + [events[2]], feed[:-1])["last"] == 200
    assert align(events + [events[2]], feed[:2] + [feed[0]]) is None
    assert segment((10, 0), (2, 0), (2, 0)) == 8


def test_missing_predictions_are_in_denominator_and_death_excludes_triple():
    replay = dict(bounds=dict(min=dict(x=0, y=0), max=dict(x=100, y=100)), map="ascent")
    rnd = dict(
        events=[
            dict(type="snapshot", actorId=1, t=t, pos=dict(x=40, y=40))
            for t in (100, 1100, 2100)
        ],
        freezetimeEndT=100,
        playerStates={"1": [dict(t=0, alive=True)]},
    )
    frame = dict(
        video_ms=1120,
        view_valid=True,
        players=[
            dict(player_uid="map-1", identity_status="unassigned", life_state="unknown")
        ],
    )
    sync = dict(first=100, last=2100, offset=0)
    (row,) = compare(replay, rnd, [frame], sync)
    assert row["eligible"] == 1 and row["available"] == 0
    rnd["events"].append(dict(type="kill", t=1700, targetId=1))
    assert list(compare(replay, rnd, [frame], sync)) == []
