"""Synthetic glyphs and an actual variable-rate video for the timer extractor."""

from fractions import Fraction

import numpy as np
import orjson
import pytest

from .countdown_capture import TimerAtlas, capture, digest, glyphs, run


def crop(label):
    """Connected test shapes with a unique four-bit code inside the border."""
    image = np.zeros((75, 120), dtype=np.uint8)
    for i, c in enumerate(label):
        x = 20 + i * 26
        tile = image[30:62, x : x + 16]
        tile[:, [0, -1]] = 255
        tile[[0, -1], :] = 255
        for j in range(4):
            if int(c) & (1 << j):
                tile[2 + j * 7 : 6 + j * 7, :] = 255
    return image


@pytest.fixture
def atlas():
    return TimerAtlas.train(
        (crop(label), label) for label in ("012", "345", "678", "901")
    )


def test_full_atlas_reads_three_glyphs_and_rejects_invalid_seconds(atlas):
    assert atlas.read(crop("139")) == 99
    assert atlas.read(crop("058")) == 58
    assert atlas.read(crop("109")) == 69
    assert atlas.read(crop("000")) == 0
    assert atlas.read(crop("060")) is None
    assert atlas.read(crop("1")) is None
    assert atlas.read(crop("")) is None
    with pytest.raises(ValueError):
        glyphs(crop("139").astype(np.float32))
    with pytest.raises(ValueError):
        glyphs(crop("059")[:, 1:])


def test_reader_abstains_on_tied_glyphs(atlas):
    copy = atlas.images.copy()
    copy[atlas.digits == 3] = copy[atlas.digits == 4][0]
    tied = TimerAtlas(atlas.digits, copy, atlas.widths)
    assert tied.read(crop("014")) is None
    assert atlas.read(crop("014")) == 14


@pytest.mark.parametrize("label", ["", "12a", "１２３", " 30", "0055", "12"])
def test_invalid_label_is_rejected(label):
    with pytest.raises(ValueError):
        TimerAtlas.train([(crop("012"), label)])


def test_incomplete_or_malformed_atlas_is_rejected(atlas, tmp_path):
    with pytest.raises(ValueError):
        TimerAtlas.train([])
    with pytest.raises(ValueError):
        TimerAtlas.train([(crop("012"), "012")])
    with pytest.raises(ValueError):
        TimerAtlas(atlas.digits.astype(float), atlas.images, atlas.widths)
    with pytest.raises(ValueError):
        TimerAtlas(atlas.digits, atlas.images * 255, atlas.widths)
    with pytest.raises(ValueError):
        TimerAtlas(atlas.digits, atlas.images, atlas.widths * 0)
    bad = tmp_path / "bad.npz"
    np.savez(
        bad,
        digits=np.array([object()], dtype=object),
        images=atlas.images,
        widths=atlas.widths,
    )
    with pytest.raises(ValueError):
        TimerAtlas.load(bad)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(start_ms=float("nan")),
        dict(start_ms=-1),
        dict(start_ms=True),
        dict(start_ms=100, rect=(0, -1, 120, 75)),
        dict(start_ms=100, rect=(0.2, 0, 120, 75)),
        dict(start_ms=100, duration_ms=4999),
    ],
)
def test_invalid_capture_is_rejected_before_opening_media(atlas, kwargs):
    with pytest.raises(ValueError, match="Invalid crop"):
        list(capture("missing", atlas, **kwargs))


def test_capture_uses_actual_pts_pins_atlas_and_declines_overwrite(atlas, tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clock.mkv"
    with av.open(str(path), "w") as video:
        stream = video.add_stream("ffv1", rate=25)
        stream.width, stream.height = 160, 96
        stream.pix_fmt = "yuv420p"
        for pts, digits in [(0, "139"), (1, "139"), (5, "138"), (7, "137")]:
            image = np.zeros((96, 160), dtype=np.uint8)
            image[4:79, 18:138] = crop(digits)
            frame = av.VideoFrame.from_ndarray(image, format="gray")
            frame.pts = pts
            frame.time_base = Fraction(1, 25)
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    atlas_file, starts, out = (
        tmp_path / name for name in ("digits.npz", "start.json", "out.json")
    )
    np.savez(atlas_file, digits=atlas.digits, images=atlas.images, widths=atlas.widths)
    starts.write_bytes(orjson.dumps({"k": 0}))
    rect = (18, 4, 120, 75)
    run(path, atlas_file, starts, out, rect)
    row = orjson.loads(out.read_bytes())
    assert row["rounds"]["k"]["readings"] == [[0, 99], [40, 99], [200, 98], [280, 97]]
    assert row["media_sha256"] == digest(path)
    assert row["atlas_sha256"] == digest(atlas_file)
    with pytest.raises(FileExistsError):
        run(path, atlas_file, starts, out, rect)
    with pytest.raises(ValueError, match="outside"):
        list(capture(path, atlas, 0, rect=(41, 0, 120, 75)))
