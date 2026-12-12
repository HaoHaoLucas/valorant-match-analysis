import pytest

from . import sensitivity


def point(uid, pts, *, t=100, accurate=1, available=1):
    row = dict(
        pid=uid, rib_ms=t, pts=pts, available=available, accurate=accurate, severe=0
    )
    if available:
        row["err"] = 1 if accurate else 4
    return row


def test_same_snapshot_at_different_actual_pts_and_missing_position(monkeypatch):
    observations = {
        30: [point("one", 130, accurate=0), point("two", 130), point("three", 130)],
        20: [
            point("one", 120),
            point("two", 120, accurate=0, available=0),
            point("four", 120),
        ],
    }
    monkeypatch.setattr(
        sensitivity, "compare", lambda a, b, c, sync: observations[sync["offset"]]
    )
    initial = {"offset": 30, "first": 0, "last": 100}
    result = sensitivity.sweep(None, None, [], initial, [0, -10])
    assert initial["offset"] == 30
    r = result["-10"]
    assert r["eligible"] == result["0"]["eligible"] == 2
    assert r["considered"] == 3
    assert r["gain_accurate"] == 1 and r["loss_accurate"] == 1
    assert r["paired"] == 1 and r["loss_available"] == 1
    assert r["before_error"] == 4 and r["after_error"] == 1


def test_ambiguous_clock_comparisons_are_rejected(monkeypatch):
    assert sensitivity.sweep(None, None, [], None, [0]) == {}
    for shifts in ([], [10], [0, 0]):
        with pytest.raises(ValueError):
            sensitivity.sweep(None, None, [], None, shifts)
    monkeypatch.setattr(
        sensitivity, "compare", lambda *args: [point("u", 10), point("u", 30)]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        sensitivity.sweep(None, None, [], dict(offset=0), [0, 10])
