"""Restart, corruption and source isolation checks for the low-I/O replay path."""

from copy import deepcopy
import gzip

import orjson
import pytest

from . import replay_archive as batch


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path
    video = root / "series.mp4"
    video.write_bytes(b"broadcast")
    pin = {key: batch.sha(key.encode()) for key in batch._REQUIRED}
    pin.update(video=video.name, media=batch.sha(video.read_bytes()))
    selection = root / "inputs.json"
    selection.write_bytes(orjson.dumps({"1-m1-r001": pin, "1-m1-r002": pin}))
    monkeypatch.setattr(batch, "_source_digest", lambda: "source-a")
    return (root / "archive", root / "capture", root, selection, root / "run")


def test_resume_only_replays_unfinished_rounds(archive, monkeypatch):
    *_, output = archive
    visits = []

    def predict(a, c, m, k, p):
        visits.append(k)
        if len(visits) == 2:
            raise RuntimeError("interruption")
        return (None if k.endswith("2") else b'{"frames":[]}'), dict(checked=True)

    monkeypatch.setattr(batch, "_predict", predict)
    with pytest.raises(RuntimeError, match="interruption"):
        batch.run(*archive)
    assert (output / "1-m1-r001.json").is_file()
    assert not (output / "predictions.json").exists()
    pins = batch.run(*archive)
    assert visits == ["1-m1-r001", "1-m1-r002", "1-m1-r002"]
    assert (
        pins
        == batch.run(*archive)
        == orjson.loads((output / "predictions.json").read_bytes())
    )
    assert len(visits) == 3
    assert not (output / "1-m1-r002.gz").exists()
    assert pins["1-m1-r002"]["candidate"] == pins["1-m1-r002"]["route"]
    assert pins["1-m1-r001"]["candidate"] == batch.sha(b'{"frames":[]}')


@pytest.mark.parametrize(
    "case", ["code", "selection", "candidate", "checkpoint", "missing", "summary"]
)
def test_restart_cannot_mix_results(archive, monkeypatch, case):
    *_, selection, out = archive
    monkeypatch.setattr(batch, "_predict", lambda *a: (b'{"frames":[]}', {}))
    batch.run(*archive)
    if case == "code":
        monkeypatch.setattr(batch, "_source_digest", lambda: "source-b")
    elif case == "selection":
        pins = orjson.loads(selection.read_bytes())
        pins["1-m1-r002"]["replay"] = "1" * 64
        selection.write_bytes(orjson.dumps(pins))
    elif case == "candidate":
        (out / "1-m1-r002.gz").write_bytes(gzip.compress(b"{}"))
    elif case == "checkpoint":
        p = out / "1-m1-r001.json"
        data = orjson.loads(p.read_bytes())
        data["pin"]["candidate"] = data["pin"]["route"]
        p.write_bytes(orjson.dumps(data))
    elif case == "missing":
        (out / "1-m1-r001.gz").unlink()
    elif case == "summary":
        (out / "predictions.json").write_bytes(b"{}")
    with pytest.raises((ValueError, FileNotFoundError)):
        batch.run(*archive)


@pytest.mark.parametrize(
    "case", ["path", "bad_hash", "wrong_media", "candidate", "invalid_key", "empty"]
)
def test_manifest_and_media_validation_before_any_prediction(
    archive, monkeypatch, case
):
    *_, media, selection, out = archive
    pin = deepcopy(orjson.loads(selection.read_bytes())["1-m1-r001"])
    key = "1-m1-r001"
    if case == "path":
        pin["video"] = "../series.mp4"
    if case == "bad_hash":
        pin["media"] = "x" * 64
    if case == "wrong_media":
        (media / "series.mp4").write_bytes(b"different")
    if case == "invalid_key":
        key = "../../1-m1-r001"
    if case == "candidate":
        pin["candidate"] = pin["route"]
    selection.write_bytes(orjson.dumps({key: pin} if case != "empty" else {}))
    monkeypatch.setattr(
        batch, "_predict", lambda *a: pytest.fail("must validate first")
    )
    with pytest.raises(ValueError):
        batch.run(*archive)
    assert not (out / "predictions.json").exists()


def test_interrupted_payload_is_checked_before_reuse(tmp_path):
    dst = tmp_path / "1-m1-r001.gz"
    dst.write_bytes(gzip.compress(b"first", mtime=0))
    batch._publish_route(tmp_path, "1-m1-r001", b"first")
    with pytest.raises(ValueError, match="Conflicting"):
        batch._publish_route(tmp_path, "1-m1-r001", b"other")
    assert gzip.decompress(dst.read_bytes()) == b"first"


def test_nested_numpy_evidence_survives_round_serialization():
    import numpy as np

    stats = {"events": [{"time": np.float64(120.5), "counts": {1: np.int64(9)}}]}
    assert orjson.loads(batch._encode(stats)) == {
        "events": [{"time": 120.5, "counts": {"1": 9}}]
    }


@pytest.mark.parametrize("workers", [0, -1, True, 1.25])
def test_invalid_worker_count_cannot_publish(archive, workers):
    with pytest.raises(ValueError, match="positive worker"):
        batch.run(*archive, workers=workers)
    assert not archive[-1].exists()


def test_work_is_grouped_by_media_and_final_order_follows_the_plan(
    archive, monkeypatch
):
    _, _, media, selection, output = archive
    pins = orjson.loads(selection.read_bytes())
    pin = next(iter(pins.values()))
    (media / "more.mp4").write_bytes((media / pin["video"]).read_bytes())
    by_round = {
        "1-m1-r001": pin,
        "2-m1-r001": dict(pin, video="more.mp4"),
        "1-m1-r002": pin,
    }
    selection.write_bytes(orjson.dumps(by_round))
    calls = []
    monkeypatch.setattr(batch, "_predict", lambda a, c, m, k, p: (calls.append(k), {}))

    class Pool:
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, func, jobs):
            return map(func, jobs)

    monkeypatch.setattr(batch, "ProcessPoolExecutor", Pool)
    assert list(batch.run(*archive, workers=4)) == list(by_round)
    assert calls == ["1-m1-r001", "1-m1-r002", "2-m1-r001"]
    previous = (output / "predictions.json").read_bytes()
    batch.run(*archive, workers=1)
    assert (output / "predictions.json").read_bytes() == previous and len(calls) == 3
