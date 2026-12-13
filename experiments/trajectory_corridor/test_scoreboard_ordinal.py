"""Synthetic-only luma tests. No archived images or match identifiers."""

import numpy as np
import pytest

from experiments.trajectory_corridor import scoreboard_ordinal as hud
from experiments.trajectory_corridor.countdown_capture import TimerAtlas


def digit(ch, height=33, width=22):
    """One connected seven-segment digit with natural horizontal cropping."""
    segs = (
        "abcdef",
        "bc",
        "abdeg",
        "abcdg",
        "bcfg",
        "acdfg",
        "acdefg",
        "abc",
        "abcdefg",
        "abcdfg",
    )
    a = np.zeros((height, width), dtype=np.uint8)
    t = 6
    mid = height // 2
    for ch0 in segs[int(ch)]:
        if ch0 == "a":
            a[:t, :] = 255
        if ch0 == "d":
            a[-t:, :] = 255
        if ch0 == "g":
            a[mid - 3 : mid + 3, :] = 255
        if ch0 == "b":
            a[: mid + 1, -t:] = 255
        if ch0 == "c":
            a[mid:, -t:] = 255
        if ch0 == "e":
            a[mid:, :t] = 255
        if ch0 == "f":
            a[: mid + 1, :t] = 255
    return a[:, a.any(axis=0)]


def header(left, right, seconds=None, compact=False):
    im = np.zeros((82, 370), np.uint8)
    x0, x1, y, h = (33, 337, 8, 32) if compact else (51, 319, 15, 33)
    for cx, value in ((x0, left), (x1, right)):
        pieces = [digit(c, h) for c in str(value)]
        x = cx - (sum(q.shape[1] for q in pieces) + 2 * (len(pieces) - 1)) // 2
        for q in pieces:
            im[y : y + h, x : x + q.shape[1]] = q
            x += q.shape[1] + 2
    if seconds is not None:
        num = f"{seconds // 60}{seconds % 60:02}"
        for cx, c in zip((160, 186, 205), num):
            q = digit(c, 32, 16)
            x = cx - q.shape[1] // 2
            im[30:62, x : x + q.shape[1]] = q
    return im


@pytest.fixture
def atlases():
    scores = hud.ScoreAtlas.train(
        (header(i, 0, compact=b), i, 0) for i in range(10) for b in (True, False)
    )
    timer = TimerAtlas.train(
        (header(0, 0, 60 + i)[:75, 125:245], f"10{i}") for i in range(10)
    )
    return scores, timer


def run(atlases, segments):
    times = []
    images = []
    for start, lhs, rhs, values in segments:
        for v in values:
            times.append(start + 99.5 - v if v >= 60 else start - v - 0.5)
            images.append(header(lhs, rhs, v))
    return hud.scan(times, images, *atlases)


@pytest.mark.parametrize("compact", [False, True])
def test_left_right_and_two_digit_scores(atlases, compact):
    for left, right in [(0, 3), (5, 9), (8, 6), (10, 3), (12, 11), (14, 13)]:
        img = header(left, right, 97, compact)
        # The independent printed round label is deliberately absent.
        raw = atlases[0].read(img)
        assert (raw["left"], raw["right"], raw["ordinal"]) == (
            left,
            right,
            1 + left + right,
        )


def test_missing_nine_needs_explicit_augmentation():
    rows = [(header(i, 0), i, 0) for i in range(9)]
    with pytest.raises(ValueError):
        hud.ScoreAtlas.train(rows)
    atlas = hud.ScoreAtlas.train(rows, rotate_six=True)
    assert atlas.derived_nine
    assert atlas.read(header(4, 9))["ordinal"] == 14


def test_clock_and_score_must_be_simultaneous(atlases):
    seq = [(10, 3, 7, [2, 99, 95, 90]), (115, 3, 8, [99, 93, 87])]
    out = run(atlases, seq)
    assert [(q["ordinal"], q["start_s"]) for q in out["accepted"]] == [
        (11, 10),
        (12, 115),
    ]
    assert hud.verify_start(out, 115, 11) == "ordinal_conflict"
    assert hud.verify_start(out, 115, 12) == "verified"
    assert hud.verify_start(out, 94, 11) == "unverified"
    images = [header(3, 7, v) for v in (2, 99, 95, 90)]
    for q in images:
        q[:60, :95] = 0
    assert not hud.scan([7.5, 10.5, 14.5, 19.5], images, *atlases)["accepted"]


def test_repeated_clip_never_selected_by_schedule(atlases):
    out = run(atlases, [(10, 2, 3, [1, 99, 94, 87]), (70, 2, 3, [1, 99, 94, 87])])
    assert not out["accepted"]
    assert all("repeated_ordinal" in q["reasons"] for q in out["rejected"])
    assert hud.verify_start(out, 10, 6) == "unverified"


def test_weak_evidence_needs_reset(atlases):
    assert not run(atlases, [(50, 2, 3, [98, 92])])["accepted"]
    q = run(atlases, [(50, 2, 3, [1, 98, 92])])["accepted"]
    assert len(q) == 1 and q[0]["basis"] == "countdown_with_reset"
    assert not run(atlases, [(50, 2, 3, [8, 98, 92])])["accepted"]
    assert not run(atlases, [(50, 2, 3, [1, 86, 80])])["accepted"]
    assert not run(atlases, [(50, 2, 3, [1, 98, 97])])["accepted"]


def test_frozen_timer_cannot_vote_repeatedly(atlases):
    images = [header(0, 0, v) for v in [1] + [98] * 10]
    assert not hud.scan([8.5] + [11 + i * 0.1 for i in range(10)], images, *atlases)[
        "accepted"
    ]


def test_reversed_score_and_half_time(atlases):
    vals = [2, 99, 96, 91]
    assert not run(atlases, [(10, 4, 2, vals), (80, 2, 5, vals)])["accepted"]
    assert len(run(atlases, [(10, 4, 7, vals), (80, 8, 4, vals)])["accepted"]) == 2
    assert not run(atlases, [(10, 2, 5, vals), (80, 2, 4, vals)])["accepted"]


def test_full_timing_run_without_context_is_not_a_live_round(atlases):
    assert not run(atlases, [(5, 2, 3, [99, 96, 91, 83])])["accepted"]


def test_two_scores_claiming_same_start_are_rejected(atlases):
    images = [header(1, 0, v) for v in (2, 99, 95, 90)] + [header(2, 0, 89)]
    assert not hud.scan([7.5, 10.5, 14.5, 19.5, 20.5], images, *atlases)["accepted"]


def test_incomplete_second_digit_and_ambiguous_templates(atlases):
    img = header(12, 1)
    img[:54, 25:43] = 0
    assert atlases[0].read(img) is None
    scores, _ = atlases
    i = np.flatnonzero(scores.digits == 1)[0]
    j = np.flatnonzero(scores.digits == 3)[0]
    scores.images[i] = scores.images[j]
    scores.widths[i] = scores.widths[j]
    assert scores.read(header(3, 1, compact=True)) is None


@pytest.mark.parametrize("times", [[1, 1], [3, 2], [-1, 0], [1, float("nan")]])
def test_invalid_pts(atlases, times):
    with pytest.raises(ValueError):
        hud.scan(times, [header(3, 5, 98)] * 2, *atlases)


@pytest.mark.parametrize("invalid", [(13, 0), (13, 11), (12, 14), (16, 14)])
def test_finished_score_is_never_a_live_round(atlases, invalid):
    a, b = invalid
    assert not run(atlases, [(100, a, b, [2, 99, 96, 91])])["accepted"]


def test_overlap_is_ambiguous_even_if_ordinal_increases(atlases):
    report = run(atlases, [(100, 0, 0, [99, 89, 79, 69]), (122, 0, 1, [90, 88, 86])])
    assert not report["accepted"]
    assert all("overlapping_openings" in q["reasons"] for q in report["rejected"])


def test_sparse_rescan_preserves_conflict_and_recovers_one_opening(
    atlases, monkeypatch
):
    from . import scoreboard_capture as capture

    key = "77-m1-r001"

    def frames(path, windows=None):
        if windows is None:
            return iter(
                [
                    (20.5, header(8, 3, 89)),
                    (23.5, header(8, 3, 86)),
                    (30.5, header(8, 3, 79)),
                    (110.5, header(8, 4, 99)),
                    (114.5, header(8, 4, 95)),
                    (118.5, header(8, 4, 91)),
                ]
            )
        assert windows == [(5, 21)]
        return iter(
            [(8.5, header(8, 3, 1)), (10.5, header(8, 3, 99)), (14.5, header(8, 3, 95))]
        )

    monkeypatch.setattr(capture, "_headers", frames)
    out = capture.inspect_video(None, {key: 10000}, *atlases, expected={key: 12})
    out.update(media_sha256="a", manifest_sha256="b")
    assert out["rounds"][key] == dict(
        start_ms=10000, coarse="unverified", status="verified"
    )
    assert capture.ordinal_status(out, key, "a", 10000, 12) == "verified"
    assert capture.opening_ms(out, 12) == 10000
    for media, start, expected in [("c", 10000, 12), ("a", 10001, 12), ("a", 10000, 1)]:
        with pytest.raises(ValueError):
            capture.ordinal_status(out, key, media, start, expected)
    out["refined"]["observations"].clear()
    with pytest.raises(ValueError):
        capture.ordinal_status(out, key, "a", 10000, 12)


def test_explicit_conflict_never_requests_a_second_decode(atlases, monkeypatch):
    from . import scoreboard_capture as capture

    key = "44-m2-r001"

    def frames(path, windows=None):
        assert windows is None
        return iter(
            [
                (8.5, header(3, 2, 1)),
                (10.5, header(3, 2, 99)),
                (14.5, header(3, 2, 95)),
                (18.5, header(3, 2, 91)),
            ]
        )

    monkeypatch.setattr(capture, "_headers", frames)
    out = capture.inspect_video(None, {key: 10000}, *atlases)
    assert out["rounds"][key]["status"] == "ordinal_conflict"
    assert out["refined"] is None
    out.update(media_sha256="a", manifest_sha256="b")
    out["coarse"]["accepted"][0]["ordinal"] = 1
    with pytest.raises(ValueError, match="decisions"):
        capture.ordinal_status(out, key, "a", 10000, 1)
