import pytest

from .pre_anchor import assess
from .supplement import support


def row(i, t=1000, hit=1):
    return dict(
        pid=str(i), rib_ms=t, pts=t + 1200, available=1, accurate=hit, severe=1 - hit
    )


def test_support_uses_other_players_once_and_nearest_snapshot():
    player = row(0)
    peers = [row(i) for i in range(1, 6)]
    nearby = [row(6, 1100), row(6, 1010, 0), row(7, 899)]
    assert support([player, *peers, *nearby], player)[1:] == (5, False)
    assert support([*peers, row(6, 900), row(7, hit=0), row(8, hit=0)], player)[1:] == (
        6,
        True,
    )
    assert support([*peers, row(6), *(row(i, hit=0) for i in range(7, 10))], player)[
        1:
    ] == (6, False)


def test_missing_repairs_and_regressions_are_scored_on_baseline_grid():
    before = [row(i, hit=int(i < 7)) for i in range(9)]
    after = [row(i, hit=int(0 < i < 8)) for i in range(9)]
    result = assess(before, after)
    assert result["counts"]["eligible"] == 9
    assert result["counts"]["gained_severe"] == 1
    assert result["counts"]["lost_severe"] == 1
    assert result["remaining"] == [after[0], after[-1]]
    with pytest.raises(ValueError, match="grid"):
        assess(before, [row(0, 1001), *after[1:]])
