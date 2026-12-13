from copy import deepcopy

import pytest

from .route_audit import SHIFTS, _stats, native_audit, stress


def route(times):
    return {
        "frames": [
            dict(
                video_ms=t,
                view_valid=True,
                players=[
                    dict(
                        player_uid="pid-7",
                        position=[10, 20],
                        identity_status="known",
                        life_state="alive",
                        life_segment_id=0,
                        method="observed",
                    )
                ],
            )
            for t in times
        ]
    }


def test_availability_and_new_discontinuities_include_frames_outside_scoring():
    before = route(range(0, 601, 100))
    before["frames"][0]["players"][0]["position"] = None
    after = route(range(0, 601, 100))
    a = after["frames"]
    a[2]["players"][0]["position"] = [55, 20]
    a[3]["players"][0]["break_before"] = True
    a[4]["players"][0]["position"] = None
    for f in a[5:]:
        f["players"][0]["life_segment_id"] = 1
    a[5]["players"][0]["position"] = [70, 20]
    a[6]["players"][0]["verified_displacement"] = True
    result = native_audit(before, after)
    counts = result["counts"]
    assert counts["common_live"] == 7
    assert counts["moved"] == 2
    assert counts["life_changes"] == 2
    assert counts["new_breaks"] == 1
    assert counts["new_available"] == counts["available"] == 6
    assert counts["lost_available"] == counts["gained_available"] == 1
    assert counts["new_flags"] == counts["introduced_flags"] == 1
    assert result["introduced"] == [
        dict(player_uid="pid-7", video_ms=200, method="observed")
    ]


@pytest.mark.parametrize("gap", ["cut", "invalid", "segment", "death", "elapsed"])
def test_no_jump_across_gap(gap):
    before = route([0, 300 if gap == "elapsed" else 100, 600])
    after = deepcopy(before)
    prev, current, _ = after["frames"]
    current["players"][0]["position"] = [95, 95]
    if gap == "cut":
        current.update(validity={"cut": True})
    elif gap == "invalid":
        prev["view_valid"] = False
    elif gap == "segment":
        prev["players"][0]["life_segment_id"] = 4
    elif gap == "death":
        prev["players"][0]["life_state"] = "dead"
    assert not native_audit(before, after)["introduced"]


def test_common_keys_across_shifts_keep_tail_and_opening_separate():
    times = [1000, 2000, 3000]
    rows = [("7", t, [10, 20], [10, 20], [10, 20]) for t in times]
    before = route([t + d for t in times for d in SHIFTS])
    after = deepcopy(before)
    before["frames"][0]["view_valid"] = after["frames"][0]["view_valid"] = False
    before["frames"][7]["players"][0]["position"] = [45, 20]
    after["frames"][-1]["players"][0]["position"] = None
    sync = dict(first=2000, last=2000, offset=0)
    audit, err = stress(rows, before, after, sync)
    for dt in SHIFTS:
        assert audit[f"opening/{dt}"]["eligible"] == 0
        assert (
            audit[f"anchored/{dt}"]["eligible"] == audit[f"tail/{dt}"]["eligible"] == 1
        )
    assert audit["opening/0"]["available_frames"] == 1
    assert audit["anchored/0"]["lost_severe"] == 1
    assert audit["anchored/0"]["gained_accurate"] == 1
    assert audit["tail/250"]["lost_available"] == 1
    assert _stats(err["opening"]) == dict(n=0)
    assert _stats(err["anchored"])["before"]["p99"] == 35
    assert _stats(err["anchored"])["after"]["p99"] == 0
    assert stress(rows, before, after, None)[0] == {}
    with pytest.raises(ValueError, match="distinct shifts"):
        stress(rows, before, after, sync, shifts=(0, 0))
    after["frames"][7]["video_ms"] += 5
    with pytest.raises(ValueError, match="Different native"):
        stress(rows, before, after, sync)


def test_mismatched_inputs_cannot_be_silently_intersected():
    before = route([100])
    after = route([105])
    with pytest.raises(ValueError, match="time"):
        native_audit(before, after)
    after = deepcopy(before)
    after["frames"][0]["players"][0]["player_uid"] = "pid-8"
    with pytest.raises(ValueError, match="player sets"):
        native_audit(before, after)
