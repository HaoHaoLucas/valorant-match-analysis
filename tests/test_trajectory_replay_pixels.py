"""Optional pixel-backed replays must fail closed on missing evidence."""
from copy import deepcopy
from fractions import Fraction
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.vod_enrichment import (
    trajectory_evidence_replay as replay,
    trajectory_focus_evidence as focus,
    trajectory_portrait_marks as marks,
    trajectory_replay_pixels as pixels,
    trajectory_route_appearance as appearance,
    trajectory_slot_visual as slots,
)


@pytest.fixture
def capture(tmp_path, monkeypatch):
    media = tmp_path / "broadcast.mp4"
    media.write_bytes(b"test source")
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    source = dict(
        media_path=str(media), media_sha256=digest, avatar_diameter_px=12,
        registration=dict(native_size=[130, 110], rect=[35, 30, 48, 48]),
    )
    raw = dict(
        provenance=dict(media_sha256=digest, matched_replay_positions_used=False),
        frames=[dict(round_uid="r", video_ms=t) for t in (15.0, 31.0, 47.0)],
    )
    rng = np.random.default_rng(123)
    frames = rng.integers(0, 256, (3, 110, 130, 3), dtype=np.uint8)

    def decode(path, times):
        assert path == media and times == [15.0, 31.0, 47.0]
        for t, frame in zip(times, frames, strict=True):
            yield int(t), Fraction(1, 1000), frame

    monkeypatch.setattr(pixels, "_decode", decode)
    output = tmp_path / "native.zip"
    seal = pixels.capture(output, raw, source)
    return SimpleNamespace(raw=raw, source=source, media=media, output=output, seal=seal, frames=frames)


def test_exact_and_scaled_readers_without_decoding(capture, monkeypatch):
    c = capture
    rect = c.source["registration"]["rect"]
    monkeypatch.setattr("av.open", lambda *_a, **_k: pytest.fail("opened video"))
    assert pixels.active(c.media) is None
    with pixels.use(c.output, c.seal, c.raw, c.source) as cache:
        pairs = list(appearance._crops_at(c.media, rect, [47.0, 15.0, 47.0]))
        assert [t for t, _ in pairs] == [15.0, 47.0]
        expected = c.frames[0, 30:78, 35:83]
        np.testing.assert_array_equal(pairs[0][1], expected)
        pairs[0][1][:] = 0
        np.testing.assert_array_equal(next(cache.crops(rect, [15]))[1], expected)
        nearest = slots.crop_reader(c.media, [23.0, 26.0, 74.0], rect, 1.5)
        assert set(nearest) == {23.0, 26.0}
        assert nearest[23.0][0] == 15 and nearest[26.0][0] == 31
        np.testing.assert_array_equal(nearest[23.0][1], cv2.resize(expected, None, fx=1.5, fy=1.5))
        assert cache.reads == 5
        assert pixels.active(c.media) is cache
        with pytest.raises(ValueError, match="grid"):
            list(appearance._crops_at(c.media, rect, [24.0]))
        with pytest.raises(ValueError, match="crop"):
            list(appearance._crops_at(c.media, [0, 0, 48, 48], [15.0]))
        with pytest.raises(ValueError, match="wrong media"):
            pixels.active(c.output)
    assert pixels.active(c.media) is None


def test_static_marks_retain_real_pixels_outside_roi(capture, monkeypatch):
    c = capture
    plan = dict(
        media_sha256=c.source["media_sha256"], rect=c.source["registration"]["rect"], diameter=12,
        requests=[dict(video_ms=31, boxes=[
            dict(detection_id="edge", center_px=[0, 0]),
            dict(detection_id="corner", center_px=[47.9, 47.9]),
        ])],
    )
    monkeypatch.setattr("av.open", lambda *_a, **_k: pytest.fail("opened video"))

    def read(spec):
        return marks.read_mark_crops(c.media, spec, verified_media_sha256=plan["media_sha256"],
                                     native_size=[130, 110])

    with pixels.use(c.output, c.seal, c.raw, c.source):
        values = read(plan)
        np.testing.assert_array_equal(values["edge"], c.frames[1, 10:51, 15:56])
        np.testing.assert_array_equal(values["corner"], c.frames[1, 58:99, 63:104])
        with pytest.raises(ValueError, match="border"):
            read(dict(plan, diameter=36))
        with pytest.raises(ValueError, match="binding"):
            read(dict(plan, rect=[14, 6, 48, 48]))
        with pytest.raises(ValueError, match="verified"):
            read(dict(plan, media_sha256="wrong"))


def test_reject_unsealed_and_unrelated_evidence(capture):
    c = capture
    with pytest.raises(FileExistsError):
        pixels.capture(c.output, c.raw, c.source)
    with pytest.raises(ValueError, match="digest"):
        with pixels.use(c.output, "0" * 64, c.raw, c.source):
            pytest.fail()
    for change in (
        dict(roster=[{"player_uid": "other"}]),
        dict(registration=dict(c.source["registration"], rect=[36, 30, 48, 48])),
        dict(avatar_diameter_px=13),
        dict(hud_card_profile="unrelated"),
    ):
        with pytest.raises(ValueError, match="round or layout"):
            with pixels.use(c.output, c.seal, c.raw, dict(c.source, **change)):
                pytest.fail()
    changed = deepcopy(c.raw)
    changed["frames"][1]["video_ms"] += 0.02
    with pytest.raises(ValueError, match="round or layout"):
        with pixels.use(c.output, c.seal, changed, c.source):
            pytest.fail()
    with pytest.raises(ValueError, match="verified media"):
        pixels.capture(c.output.with_suffix(".other"), c.raw, dict(c.source, media_sha256="x"))
    c.media.write_bytes(b"replaced broadcast")
    with pytest.raises(ValueError, match="video digest"):
        pixels.capture(c.output.with_suffix(".other"), c.raw, c.source)


def test_context_restored_if_solve_raises(capture):
    c = capture
    with pytest.raises(RuntimeError, match="aborted"):
        with pixels.use(c.output, c.seal, c.raw, c.source) as first:
            with pixels.use(c.output, c.seal, c.raw, c.source) as second:
                assert pixels.active(c.media) is second and second is not first
            assert pixels.active(c.media) is first
            raise RuntimeError("aborted")
    assert pixels.active(c.media) is None


@pytest.mark.parametrize("option", [{"pixels": "archive"}, {"pixels_sha256": "hash"},
                                     {"pixels": "archive", "pixels_sha256": "hash", "capture_pixels": "new"}])
def test_replay_rejects_incomplete_options_before_io(tmp_path, option):
    with pytest.raises(ValueError, match="SHA-256"):
        replay.replay(tmp_path / "input", tmp_path / "output", **option)


def test_standard_focus_uses_sealed_card_and_original_pixel_grid(capture, monkeypatch):
    c = capture
    source = dict(c.source, registration=dict(native_size=[1920, 1080], rect=[35, 30, 48, 48]))
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[30:78, 35:83] = c.frames[0, 30:78, 35:83]
    monkeypatch.setattr(pixels, "_decode", lambda path, times: (
        (int(t), Fraction(1, 1000), frame) for t in times
    ))
    cards = iter(({"player_uid": "one"}, None, {"player_uid": "two"}))
    monkeypatch.setattr(focus, "_templates", lambda _: {"enabled": True})
    monkeypatch.setattr(focus, "_selected_card", lambda *args: next(cards))
    archive = c.output.with_name("focus.zip")
    digest = pixels.capture(archive, c.raw, source)

    def hit(scene, t, group, image, card, *, roi):
        assert image is None
        np.testing.assert_array_equal(roi, frame[30:78, 35:83])
        return card

    monkeypatch.setattr(focus, "_read_tick", hit)
    monkeypatch.setattr("av.open", lambda *_a, **_k: pytest.fail("opened video"))
    with pixels.use(archive, digest, c.raw, source):
        rows = focus._read(SimpleNamespace(src=source), {15: {}, 31: {}, 47: {}}, {})
        assert rows == [dict(player_uid="one", section=0), dict(player_uid="two", section=1)]


@pytest.mark.parametrize("sequence", [[15, 47], [15, 31, 31, 47], [15, 33, 47], [15, 31, 47, 47]])
def test_discontinuous_decode_is_never_published(capture, monkeypatch, sequence):
    from contextlib import nullcontext

    c = capture
    scale = Fraction(1, 1000)
    stream = SimpleNamespace(time_base=scale)
    frames = [
        SimpleNamespace(pts=t, time_base=scale, is_corrupt=False, to_ndarray=lambda **kw: c.frames[0])
        for t in sequence
    ]
    fake = SimpleNamespace(streams=SimpleNamespace(video=[stream]), seek=lambda *a, **kw: None,
                           decode=lambda *_: iter(frames))
    monkeypatch.setattr(pixels, "_decode", _ORIGINAL_DECODE)
    monkeypatch.setattr("av.open", lambda *_: nullcontext(fake))
    output = c.output.with_name("missing.zip")
    with pytest.raises(ValueError, match="grid"):
        pixels.capture(output, c.raw, c.source)
    assert not output.exists()


_ORIGINAL_DECODE = pixels._decode
