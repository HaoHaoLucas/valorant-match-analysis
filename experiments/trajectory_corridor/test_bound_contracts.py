"""Synthetic checks for the frozen prediction and scoring contracts."""

import gzip

import orjson
import pytest

from experiments.trajectory_corridor import bound_archive, evidence_io, replay_archive
from experiments.trajectory_corridor.route_audit import SHIFTS
from experiments.trajectory_corridor.test_replay_archive import archive as archive
from experiments.trajectory_corridor.test_route_audit import route


@pytest.fixture
def frozen(archive, monkeypatch):
    def predict(_archive, _capture, _video, key, _pin):
        return (b'{"frames":[]}' if key.endswith("1") else None), {}

    monkeypatch.setattr(replay_archive, "_predict", predict)
    *_, selection, out = archive
    replay_archive.run(*archive)
    return out, selection, (out / "predictions.json").read_bytes()


def test_verify_changed_and_unchanged_predictions(frozen):
    out, selection, config = frozen
    verify = bound_archive.verify_predictions
    digest, protocol = verify(
        out, selection, config, expected_code=replay_archive._source_digest()
    )
    assert protocol["selection"] == replay_archive.sha(selection.read_bytes())
    assert digest == orjson.loads((out / "1-m1-r001.json").read_bytes())["protocol"]
    assert not (out / "1-m1-r002.gz").exists()
    with pytest.raises(ValueError):
        verify(out, selection, config, expected_code="other")


@pytest.mark.parametrize(
    "case", ["selection", "omit", "noop", "checksum", "missing", "blob", "protocol"]
)
def test_reject_changed_prediction_evidence(frozen, case):
    out, selection, config = frozen
    pins = orjson.loads(config)
    key = "1-m1-r001"
    checkpoint = out / (key + ".json")
    if case == "selection":
        original = orjson.loads(selection.read_bytes())
        original[key]["replay"] = "0" * 64
        selection.write_bytes(orjson.dumps(original))
    elif case == "omit":
        del pins[key]
    elif case == "noop":
        pins[key]["candidate"] = pins[key]["route"]
    elif case == "checksum":
        record = orjson.loads(checkpoint.read_bytes())
        record["actions"]["changed"] = True
        checkpoint.write_bytes(orjson.dumps(record))
    elif case == "missing":
        checkpoint.unlink()
    elif case == "blob":
        (out / (key + ".gz")).write_bytes(gzip.compress(b"{}"))
    else:
        path = out / "protocol.json"
        protocol = orjson.loads(path.read_bytes())
        protocol["code"] = "different"
        path.write_bytes(orjson.dumps(protocol))
    with pytest.raises(ValueError):
        bound_archive.verify_predictions(out, selection, orjson.dumps(pins))


@pytest.mark.parametrize(
    "source,counts,phases",
    [
        ("feed", (1, 2, 0), {"opening": 1, "anchored": 2, "tail": 1}),
        ("countdown", (0, 0, 2), {"countdown": 2}),
        ("unresolved", (0, 0, 0), {}),
    ],
)
def test_clock_sources_have_disjoint_denominators(source, counts, phases):
    stamps = (1000, 2000, 3000, 4000)
    pts = [t + shift for t in stamps for shift in SHIFTS]
    before, after = route(pts), route(pts)
    for frame in after["frames"]:
        frame["players"][0]["position"] = [65, 20]
    samples = [("7", t, (10, 20), (10, 20), (10, 20)) for t in stamps]
    sync = None if source == "unresolved" else dict(first=2000, last=3000, offset=0)
    common, arms, stress, errors = bound_archive._score_panel(
        samples, before, after, sync, source
    )
    panels = (("early", "verified"), ("main", "verified"), ("supplement", "countdown"))
    for (phase, arm), n in zip(panels, counts, strict=True):
        row = common[phase][arm]["counts"]
        assert row["eligible"] == row.get("gained_severe", 0) == n
    assert arms["verified"]["sync"] == (sync if source == "feed" else None)
    assert arms["countdown"]["sync"] == (sync if source == "countdown" else None)
    assert {k: v["eligible"] for k, v in stress.items()} == {
        f"{k}/{dt}": n for k, n in phases.items() for dt in SHIFTS
    }
    assert {k: len(v) for k, v in errors.items()} == phases


def test_partial_receipt_can_be_retried_without_overwriting(tmp_path, monkeypatch):
    path = tmp_path / "scores.json"
    content = b'{"rounds":{}}'
    factory = evidence_io.NamedTemporaryFile

    def interrupted(**kwargs):
        temp = factory(**kwargs)
        write = temp.write

        def partial(data):
            write(data[:3])
            raise OSError("interrupted")

        temp.write = partial
        return temp

    with monkeypatch.context() as m:
        m.setattr(evidence_io, "NamedTemporaryFile", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            evidence_io.publish(path, content)
    assert not path.exists() and not list(tmp_path.glob("*.tmp"))
    digest = evidence_io.publish(path, content)
    assert evidence_io.publish(path, content, resume=True) == digest
    with pytest.raises(FileExistsError):
        evidence_io.publish(path, content)
    with pytest.raises(ValueError):
        evidence_io.publish(path, b"{}", resume=True)
    assert path.read_bytes() == content


def test_previous_replay_requires_the_same_locked_selection(frozen):
    out, selection, data = frozen
    protocol = orjson.loads((out / "protocol.json").read_bytes())
    pins, info = bound_archive._baseline(out, selection, protocol, protocol["code"])
    assert pins == orjson.loads(data)
    assert info["freeze"] == replay_archive.sha(data)
    assert info["same_libraries"] is True
    with pytest.raises(ValueError, match="inputs differ"):
        bound_archive._baseline(out, selection, dict(protocol, selection="other"), None)
    with pytest.raises(ValueError, match="Unexpected replay code"):
        bound_archive._baseline(out, selection, protocol, "other")
    with pytest.raises(ValueError, match="requires baseline"):
        bound_archive._baseline(None, selection, protocol, "other")
    assert bound_archive._baseline(None, selection, protocol, None) == (None, None)


@pytest.mark.parametrize("a,b", [(0, 1), (1, 0), (1, 2), (1, 1), (0, 0)])
def test_noop_always_means_the_original_capture(tmp_path, a, b):
    from .test_matched_archive import route as example

    key = "1-m1-r001"
    original = example()

    def freeze(label, value):
        folder = tmp_path / label
        folder.mkdir()
        pin = dict(route="raw", candidate="raw")
        if value:
            item = example()
            item["frames"][0]["players"][0]["position"] = [value, 10]
            body = orjson.dumps(item)
            (folder / (key + ".gz")).write_bytes(gzip.compress(body))
            pin["candidate"] = replay_archive.sha(body)
        return folder, pin

    first, p = freeze("baseline", a)
    second, q = freeze("candidate", b)
    before, after = bound_archive._pair(key, original, second, q, first, {key: p})
    for value, item in ((a, before), (b, after)):
        if value:
            assert item["frames"][0]["players"][0]["position"] == [value, 10]
        else:
            assert item is original
    with pytest.raises(ValueError, match="Different replay inputs"):
        bound_archive._pair(
            key, original, second, q, first, {key: dict(p, media="changed")}
        )


def test_replay_comparison_rejects_life_changes_even_when_both_arms_agree(tmp_path):
    from .test_matched_archive import route as example

    key = "1-m1-r001"
    item = example()
    item["frames"][0]["players"][0]["life_state"] = "alive"
    body = orjson.dumps(item)
    (tmp_path / (key + ".gz")).write_bytes(gzip.compress(body))
    pin = dict(route="raw", candidate=replay_archive.sha(body))
    with pytest.raises(ValueError, match="life timeline"):
        bound_archive._pair(key, example(), tmp_path, pin, tmp_path, {key: pin})
