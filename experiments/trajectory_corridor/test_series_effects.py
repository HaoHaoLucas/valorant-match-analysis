from copy import deepcopy

import pytest

from .matched_archive import summarize
from .series_effects import analyze, effect


def row(n, before, gain, loss):
    return dict(
        eligible=n,
        accurate=before,
        gained_accurate=gain,
        lost_accurate=loss,
        new_accurate=before + gain - loss,
    )


def test_weighted_change_resamples_whole_series_in_stable_order():
    large = row(90, 40, 15, 0)
    small = row(10, 10, 0, 5)
    empty = row(0, 0, 0, 0)
    records = dict(b=large, a=small, c=empty)
    delta = effect(records, "accurate", repeats=1000)
    assert delta == effect(
        dict(reversed(list(records.items()))), "accurate", repeats=1000
    )
    assert delta["increased"] == ["b"] and delta["decreased"] == ["a"]
    assert delta["delta_pp"] == 10
    assert delta["interval_pp"] == pytest.approx([-50, 100 / 6])
    assert 0 < delta["valid_resamples"] < 1000
    assert delta["scored_series"] == 2
    assert effect(dict(a=empty), "accurate")["delta_pp"] is None
    assert effect(dict(a=large), "accurate")["interval_pp"] is None
    with pytest.raises(ValueError, match="Inconsistent"):
        effect(dict(a=dict(large, lost_accurate=1)), "accurate")


def test_media_leak_and_incomplete_series_rejected():
    r = dict(
        media_sha256="film",
        coverage={"adaptive": {"sync": None}},
        common={"main": {"adaptive": {"counts": row(10, 5, 1, 0)}}},
    )
    records = {"10-m1-r001": r, "20-m1-r001": dict(deepcopy(r), media_sha256="second")}
    result = dict(
        rounds=records,
        freeze="f",
        summary=summarize(records.values()),
        series={s: summarize([r]) for s in ("10", "20")},
    )
    assert (
        analyze(result, repeats=500)["effects"]["main/adaptive"]["accurate"]["delta_pp"]
        == 10
    )
    result["series"].pop("10")
    with pytest.raises(ValueError, match="summary"):
        analyze(result)
    records["20-m1-r001"]["media_sha256"] = "film"
    with pytest.raises(ValueError, match="share"):
        analyze(result)
