"""A paired comparison must handle changes in either arm and repeated series."""

from copy import deepcopy

import pytest

from .expanded import score
from .summarize import aggregate, delta, differences


def row(t, err, assigned=True):
    return dict(
        pid="u",
        rib_ms=t,
        pts=t + 100,
        err=err,
        available=int(err is not None),
        accurate=int(err is not None and err <= 3),
        severe=int(err is not None and err > 10),
        identity="assigned" if assigned else "ambiguous",
    )


def result(original, variant):
    counts, changes = score(original, variant)
    return dict(counts=counts, changes=changes)


def test_changes_include_rows_reverted_to_original_and_new_estimates():
    orig = [row(0, 2), row(1, 18), row(2, None), row(3, 6)]
    left = result(orig, [row(0, 4), orig[1], orig[2], row(3, 5)])
    right = result(orig, [orig[0], row(1, 1, False), row(2, 1, False), row(3, 7)])
    assert len(list(differences(left, right))) == 4
    c = delta(left, right)
    assert c["gained_accurate"] == 3 and c["lost_severe"] == 1
    assert c["gained_available"] == 1 and c["farther"] == 1
    assert c["both_available"] == 3 and c["closer"] == 2
    assert c["lost_assignment"] == 2


@pytest.mark.parametrize(
    "error", ["count", "row", "duplicate", "missing", "reference", "repeat", "shifts"]
)
def test_invalid_join_rejected(error):
    base = [row(0, 15)]
    left = result(base, [row(0, 8)])
    right = result(base, [row(0, 2)])
    if error == "count":
        right["counts"]["eligible"] += 1
    if error == "row":
        right["changes"][0] = (row(0, 12), row(0, 2))
    if error == "duplicate":
        right["changes"] *= 2
    if error == "missing":
        right["changes"].clear()
    record = dict(
        pin=dict(key="1-m1-r001", replay="x", sync={"offset": 0}),
        scores={
            "0": dict(
                previous=dict(main=left, early=left),
                current=dict(main=right, early=right),
            )
        },
    )
    other = deepcopy(record)
    if error != "repeat":
        other["pin"]["key"] = "1-m1-r002"
    if error == "reference":
        other["pin"]["replay"] = "y"
    if error == "shifts":
        other["scores"]["500"] = other["scores"]["0"]
    with pytest.raises(ValueError):
        aggregate([record, other])


def test_combine_only_matching_clocks_and_intersections():
    empty = result([], [])
    scope = dict(main=empty, early=empty)
    record = dict(
        pin=dict(key="1-m1-r001", replay="x", sync=None),
        scores={k: dict(current=scope, previous=scope) for k in ("0", "-200")},
        matched_main={k: dict(eligible=0) for k in ("0", "-200")},
    )
    other = deepcopy(record)
    other["pin"]["key"] = "1-m1-r002"
    other["clock"] = dict(mode="legacy", latency_ms=0)
    assert aggregate([record, other])["totals"]["0/main/matched"]["eligible"] == 0
    for mode, delay in [("consensus", 0), ("legacy", 300)]:
        with pytest.raises(ValueError, match="Mixed clock policies"):
            aggregate([record, dict(other, clock=dict(mode=mode, latency_ms=delay))])
    other["matched_main"]["0"]["eligible"] = 1
    with pytest.raises(ValueError, match="Inconsistent matched"):
        aggregate([record, other])
    del other["matched_main"]
    with pytest.raises(ValueError, match="Incomplete matched"):
        aggregate([record, other])
