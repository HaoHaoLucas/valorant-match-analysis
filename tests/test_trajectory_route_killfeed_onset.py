from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_killfeed as feed


def signatures():
    rng = np.random.default_rng(15)
    text = rng.integers(0, 255, (23, 100, 3), dtype=np.uint8)
    face = rng.integers(0, 255, (27, 46, 3), dtype=np.uint8)
    return text, face, feed._banner_signature(text, face, 1)


def event(uid, start, row=0):
    readings = [
        dict(player_uid=uid, video_ms=t, row=row, color="red", text=uid)
        for t in (start, start + 250)
    ]
    return dict(
        player_uid=uid,
        video_ms=start,
        last_seen_ms=start + 250,
        victim_status_badge=False,
        readings=readings,
    )


def example():
    crop, face, sig = signatures()
    native = [dict(video_ms=t, view_valid=True) for t in range(0, 5201, 20)]
    samples = {t: {} for t in range(0, 5250, 250)}
    for t in (2000, 2250, 2500, 2750, 3000, 3250):
        samples[t][int(t < 2750)] = sig
    return native, samples, event("p", 3000), crop, face


def test_named_banner_cannot_confirm_across_a_replay():
    readings = event("p", 1200)["readings"]
    assert len(feed._events(readings)) == 1
    assert feed._events(readings, replay_barriers=(1300,)) == []


def test_post_window_replay_cannot_confirm_the_final_live_banner(monkeypatch):
    native = [dict(video_ms=t, view_valid=True) for t in (1000, 1250)]
    readings = event("p", 1250)["readings"]
    decode = {4: [1000, 1250], 8: [1250, 1375, 1500]}
    observed = []

    def read(t, image, roster, recognizer, samples):
        observed.append(t)
        return [dict(readings[0], video_ms=t)] if t >= 1250 else []

    monkeypatch.setattr(feed, "_read_frame", read)
    result = feed._scan_readings(
        native, "video", [], None, replay_intervals=((1300, 1350),),
        read_frames=lambda path, start, end, fps: ((t, t) for t in decode[fps]),
    )
    assert max(observed) == 1250
    assert feed._events(result) == []


def test_backtrack_follows_scrolling_banner_and_retains_actual_ocr(monkeypatch):
    native, samples, e, crop, face = example()
    raw = deepcopy(e["readings"])

    def fine_frames(path, start, end, fps):
        assert fps is None
        return ((t, t) for t in range(1760, 2000, 20) if start <= t < end)

    monkeypatch.setattr(feed, "frames", fine_frames)
    monkeypatch.setattr(
        feed,
        "_banner_parts",
        lambda t: [(1, crop, 1, False, face)] if t >= 1880 else [],
    )
    feed._recover_onsets([e], samples, raw, native, "test")
    assert e["video_ms"] == 1880
    assert e["banner_onset"]["video_ms"] == 1880
    assert e["readings"] == raw
    assert e["banner_onset"]["first_named_ms"] == raw[0]["video_ms"]
    assert [s["row"] for s in e["banner_onset"]["matched_samples"]] == [1, 1, 1, 0]


@pytest.mark.parametrize(
    "case",
    [
        "other_ocr",
        "two_rows",
        "wrong_face",
        "wrong_name",
        "other_color",
        "badge",
        "rival_template",
        "revived",
        "cut",
        "confirmation_cut",
        "gap",
        "short",
        "round_start",
    ],
)
def test_backtrack_abstains_on_conflicts_or_missing_continuity(case, monkeypatch):
    native, samples, e, crop, face = example()
    events = [e]
    reads = list(e["readings"])
    sig = samples[2750][0]
    if case == "other_ocr":
        reads.append(dict(player_uid="peer", row=0, video_ms=2750))
    elif case == "two_rows":
        samples[2750][1] = sig
    elif case in ("wrong_face", "wrong_name", "other_color"):
        samples[2750][0] = feed._banner_signature(
            255 - crop if case == "wrong_name" else crop,
            255 - face if case == "wrong_face" else face,
            -1 if case == "other_color" else 1,
        )
    elif case == "badge":
        e["victim_status_badge"] = True
    elif case == "rival_template":
        events.append(event("peer", 4000))
        samples[4000][0] = samples[4250][0] = sig
    elif case == "revived":
        events.insert(0, event("p", 1000))
    elif case in ("cut", "confirmation_cut"):
        native[(2700 if case == "cut" else 3100) // 20]["view_valid"] = False
    elif case == "gap":
        native = [f for f in native if not 2350 < f["video_ms"] < 2720]
    elif case == "short":
        samples[2250].clear()
    elif case == "round_start":
        native = native[100:]

    def unexpected(*args, **kwargs):
        raise AssertionError("An unsupported onset should not enter fine search")

    monkeypatch.setattr(feed, "frames", unexpected)
    baseline = deepcopy(events)
    feed._recover_onsets(events, samples, reads, native, "test")
    assert events == baseline


def test_serial_killfeed_decode_preserves_native_times_and_pixels(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "sample.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        for i in range(24):
            rgb = np.full((64, 96, 3), (i*8, 90, 200-i*4), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    auto = list(feed.frames(path, 125, 850, fps=8))
    serial = list(feed.frames(path, 125, 850, fps=8, decode_threads=1))
    assert len(auto) > 1
    for (a, first), (b, second) in zip(auto, serial, strict=True):
        assert a == b
        np.testing.assert_array_equal(first, second)



@pytest.mark.parametrize("rect", [(1470, 90, 450, 240), (1120, 160, 450, 240)])
def test_scan_and_native_onset_read_the_configured_live_strip(rect, monkeypatch):
    x, y, _, _ = rect
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[y+11:y+36, x+145:x+250, 1] = 140
    frame[y+11:y+36, x+250:x+360, 2] = 140
    frame[y+17:y+26, x+280:x+316:3] = 210
    frame[y+16:y+22, x+386:x+410] = 150
    geometry = dict(strip_rect=rect)
    assert [row for row, *_ in feed._banner_parts(frame, **geometry)] == [0]
    if rect != feed._DEFAULT_STRIP:
        assert list(feed._banner_parts(frame)) == []

    class Recognizer:
        def text_rec(self, crops):
            return [("ABC unknown", .99)] * len(crops), None

    monkeypatch.setattr(feed, "_replay_label", lambda image, recognizer: None)
    native = [dict(video_ms=t, view_valid=True) for t in range(0, 1520, 20)]

    def decode(path, start, end, fps):
        if fps == 4:
            return [(1000, frame), (1250, frame)]
        if fps is None:
            return [(980, frame)]
        return []

    samples = {}
    readings = feed._scan_readings(native, "video", [], Recognizer(), samples, decode, **geometry)
    assert feed._unresolved_aliases(readings, samples, native, ())[0]["text"] == "ABC unknown"
    sig = samples[1000][0]
    assert feed._native_onset("video", 960, 1000, 0, (sig, sig), (), decode, **geometry) == (980, 0)


def test_invalid_killfeed_rect_and_explicit_disable_fail_closed():
    with pytest.raises(ValueError, match="must fit"):
        feed.scan({}, {"killfeed_layout": {"rect": [1600, 90, 450, 240]}})
    assert feed.scan({}, {"killfeed_layout": None}) == {
        "status": "layout_disabled", "events": [], "killfeed_layout": None,
    }



def test_vertical_overlay_shift_can_hide_the_sixth_row_from_stock_reader():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    rect = (1470, 129, 450, 240)
    y = 129 + round(23 + 5 * 39.1)
    frame[y-12:y+13, 1615:1720, 1] = 140
    frame[y-12:y+13, 1720:1830, 2] = 140
    assert list(feed._banner_parts(frame)) == []
    assert [row for row, *_ in feed._banner_parts(frame, rect)] == [5]


@pytest.mark.parametrize(
    "flags, clock, replay_label, detected",
    [
        ({}, True, False, True),
        ({}, False, False, False),
        ({}, True, True, False),
        ({"broadcast_replay": True}, True, False, False),
        ({"clock_span_kind": "missing"}, True, False, False),
        ({"cut": True}, True, False, False),
    ],
)
def test_live_killfeed_without_a_registered_minimap(monkeypatch, flags, clock, replay_label, detected):
    native = [
        dict(video_ms=t, view_valid=False, validity=dict(layout_valid=False, registration_valid=False, **flags))
        for t in (1000, 1250, 1500)
    ]
    reads = event("frzgod", 1250)["readings"]

    def read(t, image, roster, recognizer, samples):
        return [dict(r, replay_label_score=.99 if replay_label else None) for r in reads if r["video_ms"] == t]

    monkeypatch.setattr(feed, "_read_frame", read)
    monkeypatch.setattr(feed, "_live_action_clock", lambda image, recognizer, round_uid: clock)
    result = feed._scan_readings(
        native, "video", [], None,
        read_frames=lambda path, start, end, fps: ((f["video_ms"], None) for f in native),
    )
    assert bool(feed._events(result)) == detected


@pytest.mark.parametrize(
    "round_label, clock, expected",
    [("ROUND 10", "1:32", True), ("ROUND 9", "1:32", False), ("ROUND 10", "0:00", False)],
)
def test_live_action_clock_matches_the_round(round_label, clock, expected):
    image = np.zeros((160, 240, 3), dtype=np.uint8)

    def recognize(crop, use_cls):
        return [(None, round_label, .99), (None, clock, .99)], None

    assert feed._live_action_clock(image, recognize, "98-m1-r010") is expected
