"""A candidate cannot improve by dropping a hard snapshot or changing media."""

from copy import deepcopy
import gzip

import orjson
import pytest

from .expanded import sha
from .matched_archive import check_timeline, frozen_candidate, matched, summarize


def row(t, pts, ok, *, present=1):
    return dict(
        pid="7",
        rib_ms=t,
        pts=pts,
        accurate=ok,
        available=present,
        severe=int(present and not ok),
    )


def test_common_snapshot_intersection_preserves_different_pts_and_missing_estimates():
    before = [row(100, 50, 1), row(200, 150, 0), row(300, 250, 1)]
    trial = [row(100, 50, 0), row(200, 150, 1), row(300, 250, 0, present=0)]
    fixed = [row(300, 210, 1), row(200, 110, 0)]
    out = matched(dict(original=(before, trial), fixed=(fixed, fixed)))
    counts = out["original"]["counts"]
    assert counts["considered"] == 3
    assert counts["eligible"] == 2
    assert counts["lost_available"] == counts["gained_accurate"] == 1
    assert counts["lost_accurate"] == counts["lost_severe"] == 1
    assert counts["gained_severe"] == 0
    assert out["fixed"]["counts"]["eligible"] == 2
    assert out["fixed"]["counts"]["changed"] == 0


def test_unaligned_rounds_remain_in_the_report():
    a = [row(100, 30, 0)]
    result = matched(dict(original=(a, a), adaptive=([], [])))
    record = dict(
        coverage=dict(original=dict(sync={"first": 1}), adaptive=dict(sync=None)),
        common=dict(main=result),
    )
    totals = summarize([record, record])
    assert totals["main/original"]["aligned_rounds"] == 2
    assert totals["main/original"]["considered"] == 2
    assert totals["main/adaptive"]["aligned_rounds"] == 0
    for counts in totals.values():
        assert counts["rounds"] == 2
        assert counts["eligible"] == counts["scored_rounds"] == 0


def test_dropping_or_moving_samples_is_not_permitted():
    a = [row(100, 30, 0)]
    with pytest.raises(ValueError, match="Different candidate"):
        matched({"clock": (a, [])})
    with pytest.raises(ValueError, match="grid"):
        matched({"clock": (a, [row(100, 31, 0)])})
    with pytest.raises(ValueError, match="Duplicate"):
        matched({"clock": (a + a, a)})


def route():
    return dict(
        asset_id="video",
        map_uid="1-m1",
        roster=[dict(player_uid="1-m1-7")],
        coordinate_space="plot_percent",
        frames=[
            dict(
                video_ms=10, round_uid="1-m1-r001", players=[dict(player_uid="1-m1-7")]
            )
        ],
        provenance=dict(
            upstream=dict(media_sha256="a", matched_replay_positions_used=False)
        ),
    )


@pytest.mark.parametrize(
    "cause", ["media", "leak", "round", "time", "missing", "duplicate", "map", "uid"]
)
def test_candidate_requires_same_observation_timeline(cause):
    a = route()
    b = deepcopy(a)
    check_timeline("1-m1-r001", a, b)
    frame = b["frames"][0]
    if cause == "media":
        b["provenance"]["upstream"]["media_sha256"] = "b"
    elif cause == "leak":
        b["provenance"]["upstream"]["matched_replay_positions_used"] = True
    elif cause == "round":
        frame["round_uid"] = "1-m1-r002"
    elif cause == "time":
        frame["video_ms"] += 1
    elif cause == "missing":
        b["frames"] = []
    elif cause == "duplicate":
        frame["players"] *= 2
    elif cause == "map":
        b["map_uid"] = "1-m2"
    else:
        frame["players"][0]["player_uid"] = "other"
    with pytest.raises(ValueError):
        check_timeline("1-m1-r001", a, b)


def test_only_pinned_predictions_are_scored(tmp_path):
    a = route()
    pin = dict(route="original", candidate="original")
    key = "1-m1-r001"
    assert frozen_candidate(tmp_path, key, pin, a) is a
    data = orjson.dumps(a)
    path = tmp_path / (key + ".gz")
    path.write_bytes(gzip.compress(data))
    pin["candidate"] = sha(data)
    assert frozen_candidate(tmp_path, key, pin, a) == a
    path.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Changed candidate"):
        frozen_candidate(tmp_path, key, pin, a)


def test_overall_contrast_separates_timing_and_reconstruction():
    from .matched_archive import compare_recipes, summarize_recipes

    a = [
        dict(row(10, 50, 0), err=20),
        dict(row(20, 60, 1), err=1),
        dict(row(30, 70, 1), err=1),
    ]
    b = [dict(row(10, 40, 1), err=2), dict(row(20, 50, 0), err=11)]
    c = [b[0], dict(row(20, 50, 1), err=1)]
    cross = compare_recipes(dict(original=(a, a), adaptive=(b, c)))
    assert cross["original/before"]["eligible"] == 2
    assert cross["original/before"]["considered"] == 3
    assert cross["adaptive/before"]["gain_accurate"] == 1
    assert cross["adaptive/before"]["loss_accurate"] == 1
    assert cross["adaptive/after"]["gain_accurate"] == 1
    assert cross["adaptive/after"]["loss_accurate"] == 0
    record = dict(overall={"main": cross})
    totals = summarize_recipes([record, record])
    assert totals["main/adaptive/after"]["gain_accurate"] == 2
    assert totals["main/adaptive/after"]["after_error"] == 6


def test_input_visibility_and_reference_provenance_are_frozen():
    a = route()
    b = deepcopy(a)
    b["frames"][0]["view_valid"] = True
    with pytest.raises(ValueError, match="grid"):
        check_timeline("1-m1-r001", a, b)
    a["provenance"]["upstream"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="provenance"):
        check_timeline("1-m1-r001", a, b)
