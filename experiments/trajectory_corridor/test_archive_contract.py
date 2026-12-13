from copy import deepcopy

import orjson
import pytest

from . import replay_archive
from .archive_contract import check_grid, check_windows, unique_rounds
from .matched_archive import check_timeline
from .route_audit import native_audit
from .test_matched_archive import route as example_route
from .test_replay_archive import archive as archive
from .test_route_audit import route


@pytest.mark.parametrize(
    "keys",
    [
        ("1-m2-r01", "1-m2-r001"),
        ("1-m2-r000",),
        ("01-m2-r003",),
        ("1-m02-r003",),
        ("1-m2-r003/other",),
    ],
)
def test_numeric_round_identity_is_unique(keys):
    pins = dict.fromkeys(keys, {})
    with pytest.raises(ValueError):
        unique_rounds(pins)
    with pytest.raises(ValueError):
        replay_archive._manifest(orjson.dumps(pins))


def test_no_double_counted_video_interval():
    check_windows([("a", "s", 1, 100), ("b", "t", 1, 100), ("c", "s", 101, 200)])
    with pytest.raises(ValueError, match="Overlapping"):
        check_windows([("c", "s", 100, 200), ("a", "s", 1, 100)])


@pytest.mark.parametrize(
    "field,value",
    [
        ("round_uid", "1-m1-r002"),
        ("video_ms", 60010),
        ("video_ms", float("nan")),
        ("view_valid", False),
        ("frame_id", "different"),
        ("cut", True),
        ("validity", {"cut": True}),
    ],
)
def test_native_archive_and_candidate_must_match_original_grid(field, value):
    a = example_route()
    b = deepcopy(a)
    b["frames"][0][field] = value
    with pytest.raises(ValueError, match="grid"):
        check_grid("1-m1-r001", b["frames"], a["frames"])
    with pytest.raises(ValueError, match="grid"):
        check_timeline("1-m1-r001", a, b)


@pytest.mark.parametrize(
    "field,value",
    [("life_segment_id", 2), ("life_state", "dead"), ("life_observed_at_ms", 11)],
)
def test_position_experiment_cannot_change_life_decisions(field, value):
    a = example_route()
    b = deepcopy(a)
    b["frames"][0]["players"][0][field] = value
    with pytest.raises(ValueError, match="life"):
        check_timeline("1-m1-r001", a, b)


@pytest.mark.parametrize(
    "delta,category",
    [
        (dict(break_before=True), "segmented_flags"),
        (dict(life_segment_id=2), "segmented_flags"),
        (dict(position=None), "withdrawn_flags"),
        (dict(position=[11, 21]), "resolved_flags"),
    ],
)
def test_retreat_is_distinct_from_corrected_motion(delta, category):
    a = route([0, 100])
    a["frames"][-1]["players"][0]["position"] = [85, 60]
    b = deepcopy(a)
    b["frames"][-1]["players"][0].update(delta)
    counts = native_audit(a, b)["counts"]
    assert counts["flags"] == 1 and counts["new_flags"] == 0
    assert counts[category] == 1
    assert (
        sum(
            counts.get(k, 0)
            for k in ("segmented_flags", "withdrawn_flags", "resolved_flags")
        )
        == 1
    )


@pytest.mark.parametrize("change", ["selection", "code", "worker"])
def test_protocol_drift_cannot_publish_bad_checkpoint(archive, monkeypatch, change):
    *_, selection, output = archive
    before = selection.read_bytes()
    calls = []
    code = ["source-a"]
    monkeypatch.setattr(replay_archive, "_source_digest", lambda: code[0])

    def predict(a, c, v, key, p):
        calls.append(key)
        if change == "code":
            code[0] = "changed"
        elif change == "selection":
            selection.write_bytes(before + b" ")
        return b'{"frames":[]}', {}

    with monkeypatch.context() as patch:
        patch.setattr(replay_archive, "_predict", predict)
        if change == "worker":
            original = replay_archive._run_media

            def switched(job):
                code[0] = "another-worker"
                return original(job)

            patch.setattr(replay_archive, "_run_media", switched)
        with pytest.raises(ValueError, match="changed during replay"):
            replay_archive.run(*archive)
    assert not (output / "predictions.json").exists()
    assert not list(output.glob("*-r*.json")) and not list(output.glob("*.gz"))
    if change == "worker":
        assert not calls
    selection.write_bytes(before)
    code[0] = "source-a"
    calls.clear()
    monkeypatch.setattr(
        replay_archive, "_predict", lambda a, c, v, key, p: (calls.append(key), {})
    )
    replay_archive.run(*archive)
    assert calls == list(orjson.loads(before))
