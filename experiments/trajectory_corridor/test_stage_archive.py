import hashlib

import orjson
import pytest

from . import stage_archive as stage


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def batch(tmp_path):
    archive, capture, media, selection, cache = (
        tmp_path / s for s in ("archive", "capture", "media", "pins", "cache")
    )
    media.mkdir()
    video = media / "video.mp4"
    video.write_bytes(b"one video and two rounds")
    pins = {}
    for key in ("2-m3-r001", "2-m3-r002"):
        done = {}
        for root, group, fields in (
            (archive, "files", stage._ARCHIVE),
            (capture, "inputs", stage._CAPTURE),
        ):
            base = root / key
            base.mkdir(parents=True)
            done[group] = {}
            for name in fields:
                value = (name + key).encode()
                (base / name).write_bytes(value)
                done[group][name] = digest(value)
        payload = orjson.dumps(done)
        (archive / key / "done.json").write_bytes(payload)
        pins[key] = dict(
            receipt=done["files"]["receipt.json"],
            feed=done["files"]["feed.json"],
            context=done["inputs"]["context.json"],
            done=digest(payload),
            route="a" * 64,
            raw="b" * 64,
            replay="c" * 64,
            media=digest(video.read_bytes()),
            video=video.name,
        )
    selection.write_bytes(orjson.dumps(pins))
    return archive, capture, media, selection, cache


def test_one_sequential_copy_per_video_and_source_free_resume(batch, monkeypatch):
    calls = []
    transfer = stage._transfer

    def watched(path, stream, rate):
        calls.append(path)
        return transfer(path, stream, rate)

    monkeypatch.setattr(stage, "_transfer", watched)
    archive, capture, media, _, cache = batch
    result = stage.stage(*batch)
    assert result == dict(
        rounds=2,
        videos=1,
        bytes_copied=sum(
            p.stat().st_size
            for data in (archive, capture, media)
            for p in data.rglob("*")
            if p.is_file()
        ),
    )
    assert len(calls) == len(set(calls)) == 15
    for path in archive, capture, media:
        path.rename(path.with_suffix(".offline"))
    assert stage.stage(*batch)["bytes_copied"] == 0
    assert len(calls) == 15
    assert (cache / "clips" / "video.mp4").read_bytes() == b"one video and two rounds"


@pytest.mark.parametrize("index", [0, 1, 2])
def test_corrupt_input_is_not_published_and_clean_inputs_can_resume(batch, index):
    source = batch[index]
    victim = next(f for f in sorted(source.rglob("*")) if f.is_file())
    original = victim.read_bytes()
    victim.write_bytes(b"partial source")
    with pytest.raises(ValueError, match="Source digest mismatch"):
        stage.stage(*batch)
    assert not (
        batch[-1] / ("out", "initial", "clips")[index] / victim.relative_to(source)
    ).exists()
    assert not list(batch[-1].rglob("*.part"))
    victim.write_bytes(original)
    assert stage.stage(*batch)["bytes_copied"] > 0


def test_corrupt_cache_is_preserved_and_rejected(batch):
    stage.stage(*batch)
    local = batch[-1] / "clips/video.mp4"
    local.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Cache digest mismatch"):
        stage.stage(*batch)
    assert local.read_bytes() == b"bad"


def test_interrupted_read_never_publishes_partial_copy(batch, monkeypatch):
    def interrupted(source, target, rate):
        target.write(b"partial")
        raise OSError("read failed")

    monkeypatch.setattr(stage, "_transfer", interrupted)
    with pytest.raises(OSError, match="read failed"):
        stage.stage(*batch)
    assert not list(batch[-1].rglob("*.part"))
    assert not list(batch[-1].rglob("done.json"))


def test_transfer_charges_each_chunk_including_short_read(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(stage.time, "sleep", sleeps.append)
    monkeypatch.setattr(stage.time, "monotonic", lambda: 3)
    monkeypatch.setattr(stage, "_BLOCK", 4)
    data = b"123456789"
    path = tmp_path / "test"
    path.write_bytes(data)
    with (tmp_path / "out").open("wb") as out:
        assert stage._transfer(path, out, 8) == digest(data)
    assert sleeps == [0.5, 0.5, 0.125]


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_invalid_rate(batch, rate):
    with pytest.raises(ValueError, match="rate"):
        stage.stage(*batch, mib_per_second=rate)


def test_no_ambiguous_or_redirected_inputs(batch):
    archive, capture, media, selection, cache = batch
    with pytest.raises(ValueError, match="separate"):
        stage.stage(*batch[:-1], media / "local")
    pins = orjson.loads(selection.read_bytes())
    pins["2-m3-r002"]["media"] = "1" * 64
    selection.write_bytes(orjson.dumps(pins))
    with pytest.raises(ValueError, match="Conflicting"):
        stage.stage(*batch)
    assert not cache.exists()
    pins["2-m3-r002"]["video"] = "../other"
    selection.write_bytes(orjson.dumps(pins))
    with pytest.raises(ValueError, match="filename"):
        stage.stage(*batch)
    assert all(p.exists() for p in (archive, capture, media))


def test_receipt_cannot_override_selection(batch):
    selection = batch[-2]
    pins = orjson.loads(selection.read_bytes())
    pins["2-m3-r001"]["context"] = "f" * 64
    selection.write_bytes(orjson.dumps(pins))
    with pytest.raises(ValueError, match="disagrees"):
        stage.stage(*batch)
