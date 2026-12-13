"""A final live banner can be confirmed only within continuous live coverage."""

from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment import trajectory_reconstruction as reconstruction
from src.vod_enrichment import trajectory_route_killfeed as feed


def _span(start, end, kind="live"):
    return dict(
        video_start_ms=start,
        video_end_ms=end,
        action_start_ms=start,
        action_end_ms=end,
        kind=kind,
        error_ms=0,
    )


def _run(
    monkeypatch,
    rows,
    *,
    replay=(),
    unknown=False,
    label=False,
    rid="map-r007",
    visible=True,
    initial=1000,
    new_name=False,
    overread=False,
):
    # No files, images, registry, OCR package, model or real roster are read.
    monkeypatch.setitem(
        sys.modules, "rapidocr_onnxruntime", SimpleNamespace(RapidOCR=lambda **kw: None)
    )
    monkeypatch.setattr(
        feed, "find_spec", lambda name: SimpleNamespace(origin="mock/ocr.py")
    )
    monkeypatch.setattr(metadata, "version", lambda name: "mock")
    monkeypatch.setattr(reconstruction, "sha", lambda path: "mock")
    registry = SimpleNamespace(
        with_name=lambda name: SimpleNamespace(read_bytes=lambda: b"{}")
    )
    monkeypatch.setattr(
        feed, "Path", lambda p: registry if p == feed.__file__ else Path(p)
    )
    monkeypatch.setattr(feed, "_aliases", lambda registry: {})
    native = [
        dict(round_uid=rid, video_ms=t, view_valid=visible or t < 1000)
        for t in (0, 250, 500, 750, 1000)
    ]
    bundle = dict(
        asset_id="asset", frames=native, roster=[], broadcast_replay_intervals_ms=replay
    )
    source = dict(media_path="mock")
    if rows is not None:
        source["clock_segments"] = rows
    seen = []
    stops = []

    def decode(path, start, end, fps):
        if fps == 4:
            return [(f["video_ms"], None) for f in native]
        assert fps == 8
        stops.append(end)
        return [
            (t, None) for t in (1000, 1125, 1250, 1300, 1375) if overread or t < end
        ]

    def read(t, image, *, samples, **kwargs):
        seen.append(t)
        if t < initial or (t == 1000 and not visible):
            return []
        signature = (1, 30, np.array([1, 0]), np.array([1, 0]))
        samples[t] = {0: signature}
        row = dict(
            video_ms=t,
            player_uid=None if unknown else "p",
            color="red",
            text="synthetic",
            row=0,
            victim_status_badge=False,
            ocr_score=0.99,
        )
        if label and t > 1000:
            row["replay_label_score"] = 0.99
        rows = [row]
        if new_name and t > 1000:
            rows.append(dict(row, row=1, player_uid="late"))
        return rows

    monkeypatch.setattr(feed, "frames", decode)
    monkeypatch.setattr(feed, "_read_frame", read)
    return feed.scan(bundle, source), seen, stops


@pytest.mark.parametrize("kind", ["pause", "missing", "replay", "gap"])
@pytest.mark.parametrize("end", [1020, 1200])
def test_nonlive_clock_blocks_confirmation_even_when_the_next_sample_is_live(
    monkeypatch, kind, end
):
    rows = [_span(0, 1010), _span(end, 1500)]
    if kind != "gap":
        rows.append(_span(1010, end, kind))
    out, seen, stops = _run(monkeypatch, {"7": rows})
    assert not out["events"] and not out["unresolved_aliases"]
    assert max(seen) == 1000 and stops == [1010]


@pytest.mark.parametrize(
    "edge,confirmed",
    [
        (1000, False),
        (1000.5, False),
        (1125, False),
        (1125.0001, True),
        (1250, True),
        (1500, True),
    ],
)
def test_clock_end_is_exclusive_and_never_extrapolated(monkeypatch, edge, confirmed):
    result, seen, stops = _run(monkeypatch, {"7": [_span(0, edge)]})
    assert bool(result["events"]) is confirmed
    assert stops == ([] if edge == 1000 else [min(1300, edge)])
    assert all(t < min(edge, 1300) for t in seen if t > 1000)
    if confirmed:
        assert result["events"][0]["video_ms"] == 1000
        assert result["events"][0]["readings"][1]["video_ms"] == 1125


@pytest.mark.parametrize(
    "mapping",
    [
        None,
        {},
        {"3": [_span(0, 1010)]},
        {"7": None},
        {"7": [_span(0, 1000), _span(1000, 1010), _span(1010, 1300)]},
        {"7": [_span(1100, 1350), _span(0, 1100)]},
    ],
)
def test_legacy_and_contiguous_live_spans_preserve_confirmation(monkeypatch, mapping):
    out, seen, stops = _run(monkeypatch, mapping, new_name=True)
    assert [(e["player_uid"], e["video_ms"]) for e in out["events"]] == [("p", 1000)]
    assert stops == [1300] and max(seen) == 1250


@pytest.mark.parametrize(
    "mapping",
    [{"7": []}, {"7": [_span(1001, 1500)]}, {"7": [_span(0, 950), _span(1100, 1400)]}],
)
def test_no_live_span_covering_the_native_endpoint_stops_extra_reads(
    monkeypatch, mapping
):
    out, _, stops = _run(monkeypatch, mapping)
    assert not out["events"] and stops == []


@pytest.mark.parametrize(
    "replay,expected",
    [
        (((1001, 1020),), False),
        (((1125, 1200),), False),
        (((1125.001, 1250),), True),
        (((900, 1000),), True),
    ],
)
def test_replay_intervals_are_independent_and_half_open(monkeypatch, replay, expected):
    out, _, _ = _run(monkeypatch, {"7": [_span(0, 2000)]}, replay=replay)
    assert bool(out["events"]) is expected


def test_replay_graphic_in_confirmation_is_still_rejected(monkeypatch):
    out, _, _ = _run(monkeypatch, {"7": [_span(0, 1400)]}, label=True)
    assert not out["events"]


def test_extra_reads_may_not_add_a_victim_missing_at_the_endpoint(monkeypatch):
    out, _, _ = _run(monkeypatch, {"7": [_span(0, 1400)]}, initial=1125)
    assert not out["events"]


def test_no_terminal_read_for_an_invalid_last_native_frame(monkeypatch):
    out, _, stops = _run(monkeypatch, {"7": [_span(0, 1400)]}, visible=False)
    assert not out["events"] and stops == []


@pytest.mark.parametrize("stop,review", [(1010, False), (1400, True)])
def test_terminal_unresolved_alias_uses_the_same_barrier(monkeypatch, stop, review):
    out, _, _ = _run(monkeypatch, {"7": [_span(0, stop)]}, unknown=True)
    assert bool(out["unresolved_aliases"]) is review


def test_clock_cannot_be_bound_to_an_unrecognized_round_id(monkeypatch):
    out, _, stops = _run(monkeypatch, {"7": [_span(0, 1400)]}, rid="unbound")
    assert not out["events"] and stops == []


def test_old_positional_signature_needs_no_clock_argument(monkeypatch):
    native = [dict(video_ms=t, view_valid=True) for t in (0, 1000)]

    def decode(path, start, end, fps):
        return [(t, None) for t in ((0, 1000) if fps == 4 else (1000, 1125))]

    def read(t, image, **kwargs):
        return [dict(video_ms=t, player_uid="p", color="red")] if t >= 1000 else []

    monkeypatch.setattr(feed, "_read_frame", read)
    readings = feed._scan_readings(native, "mock", [], None, {}, decode, (), {}, {})
    assert [e["video_ms"] for e in feed._events(readings)] == [1000]


def test_overreading_decoder_cannot_confirm_at_or_beyond_clock_end(monkeypatch):
    out, seen, stops = _run(monkeypatch, {"7": [_span(0, 1125)]}, overread=True)
    assert not out["events"] and stops == [1125] and max(seen) == 1000


def test_overlapping_clocks_fail_the_same_validation_as_the_timeline(monkeypatch):
    with pytest.raises(ValueError, match="overlap"):
        _run(monkeypatch, {"7": [_span(0, 1100), _span(1090, 1500)]})
