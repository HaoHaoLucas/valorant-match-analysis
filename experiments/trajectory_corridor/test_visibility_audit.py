from copy import deepcopy

import pytest

from .visibility_audit import classify, consensus, series_summary


SAMPLE = dict(detection_id="r:100:0", pts=100., pixel_hash="a" * 64)
POLICY = dict(score_threshold=.9, margin_threshold=.2, readability_threshold=.8)


def votes(a="CYtw", b="PYtwo"):
    return [dict(SAMPLE, reader=reader, code=code) for reader, code in zip(("a", "b"), (a, b), strict=True)]


def measure(a="CYtw", b="PYtwo", **outputs):
    row = dict(consensus(SAMPLE, votes(a, b)), predicted_color="teal", readability_probability=.8,
               identity_probabilities={"neon": .9, "non_player": .1})
    return classify({**row, **outputs}, policy=POLICY)


def test_readability_and_rim_are_separate_from_physical_occlusion():
    pair = votes()
    original = deepcopy(pair)
    assert consensus(SAMPLE, pair) == dict(
        visibility=None, readability="readable", team_color="teal", flags=["white_highlight"]
    )
    assert pair == original
    assert consensus(SAMPLE, votes("C?r", "CYt")) == dict(
        visibility="clear", readability=None, team_color=None, flags=[]
    )


@pytest.mark.parametrize("change", [
    {"detection_id": "another"}, {"pts": 100.00001}, {"pixel_hash": "b" * 64}, {"reader": "a"},
    {"code": "NUt"}, {"code": "NY?"}, {"code": "CYtt"}, {"code": "CYrww"},
    {"code": "C?t?"},
])
def test_reject_stale_duplicate_and_malformed_reads(change):
    pair = votes()
    pair[1].update(change)
    with pytest.raises(ValueError):
        consensus(SAMPLE, pair)


def test_no_single_reader_and_no_inferred_color():
    with pytest.raises(ValueError):
        consensus(SAMPLE, votes()[:1])
    r = measure("C??", "C??")
    assert r["readable"] is None and r["color_coverage"] is None and r["color_yield"] is None


def test_color_abstention_does_not_enter_accepted_agreement():
    r = measure(predicted_color=None)
    assert r["color_coverage"] is False and r["color_yield"] is False and r["color_agreement"] is None
    assert measure(predicted_color="red")["color_agreement"] is False
    assert measure()["color_agreement"] is True


def test_unreadable_is_not_an_identity_error():
    r = measure("SU?o", "PU?o")
    assert r["unreadable_accept"] is True and r["nonportrait_accept"] is None
    assert r["readability_false_positive"] is True and r["readability_true_positive"] is None
    assert r["readability_brier"] == pytest.approx(.64)
    assert measure("NU?s", "NU?s")["nonportrait_accept"] is True
    assert measure("NU?s", "SU?s")["nonportrait_accept"] is None


@pytest.mark.parametrize("outputs", [
    dict(readability_probability=.79999),
    dict(identity_probabilities={"non_player": .99, "neon": .01}),
    dict(identity_probabilities={"unknown": .99, "neon": .01}),
    dict(identity_probabilities={"viper": .89, "neon": .11}),
])
def test_accepted_means_the_gate_passed_for_a_real_agent(outputs):
    assert measure(**outputs)["readable_accept"] is False


@pytest.mark.parametrize("outputs", [
    dict(readability_probability=float("nan")),
    dict(predicted_color="white"),
    dict(identity_probabilities={"non_player": .02, "neon": .01}),
    dict(identity_probabilities={"non_player": 0., "neon": 1.3}),
])
def test_invalid_predictions_are_rejected(outputs):
    with pytest.raises(ValueError):
        measure(**outputs)


def test_series_interval_uses_whole_series_and_only_evaluable_denominators():
    data = [dict(series="a", x=True), dict(series="a", x=False), dict(series="a", x=None),
            dict(series="b", x=True), dict(series="c", x=None)]
    summary = series_summary(data, "x", repetitions=1000)
    assert summary == dict(total=2, count=3, mean=2/3, ci95=[.5, 1.], series=2,
                           unsupported_series=["c"], by_series={"a": [1, 2], "b": [1, 1]})
    assert series_summary(data[:2], "x")["ci95"] is None
    assert series_summary(data[-1:], "x")["mean"] is None
    assert series_summary([], "x")["count"] == 0
