import copy
import gzip
import hashlib
import json

import pytest

from experiments.trajectory_corridor import visibility_observations as visibility
from src.vod_enrichment import trajectory_observations as observations
from src.vod_enrichment.trajectory_evidence_replay import _observation_input
from src.vod_enrichment.trajectory_pipeline import encode


@pytest.fixture
def sample():
    detector = dict(detection_id="a", detector_score=.87, center_px=[8, 7], center_plot=[5, 4],
                    visual_identity_scores={"u": .56}, visual_team_uid="A")
    frames = [dict(round_uid="r", video_ms=t, view_valid=t != 4, validity={},
                   players=[dict(player_uid="u", life_state="alive", position=None)])
              for t in (1, 2, 3, 4)]
    frames[0]["players"][0].update(position=[5, 4], position_source="observed", observation_ids=["a"])
    samples = [dict(round_uid="r", video_ms=t, view_valid=t != 4, roi_px=[0, 0, 30, 30],
                    segment_id=1, cut=False, detections=[detector] if t == 1 else [])
               for t in (1, 3, 4)]
    raw = dict(frames=frames, map_uid="m", asset_id="v", roster=[{"player_uid": "u"}],
               route_hud=[dict(round_uid="r", video_ms=3, hud_life={"slots": []})],
               spike_carrier_samples={2.0: {"a": 4}}, observations=samples,
               provenance=dict(matched_replay_positions_used=False, media_sha256="media",
                               upstream=dict(method="visual_evidence", old_positions_used=False,
                                             models_sha256="models")))
    feed = dict(round_uid="r", asset_id="v", events=[dict(video_ms=2, player_uid="u")])
    native = copy.deepcopy(samples[:2])
    native[0]["detections"][0].update(
        portrait=dict(identity_probabilities=dict(omen=.7, non_player=.3), readability_probability=.62),
        team_color=dict(probabilities=dict(teal=.8, red=.2)))
    return raw, feed, native


def test_one_center_can_have_two_candidates_but_only_one_observed_owner(tmp_path, sample):
    raw, feed, native = sample
    raw["roster"].append({"player_uid": "v"})
    for frame in raw["frames"]:
        frame["players"].append(dict(player_uid="v", life_state="alive", position=None))
    raw["observations"][0]["detections"][0]["visual_identity_scores"]["v"] = .44
    observations.seal(tmp_path / "candidates", raw, feed, native=native)
    first, second = raw["frames"][0]["players"]
    second.update(first, player_uid="v")
    with pytest.raises(ValueError, match="same detection"):
        observations.seal(tmp_path / "conflict", raw, feed, native=native)
    assert not (tmp_path / "conflict").exists()


def test_frozen_round_is_reusable_and_separates_scores_and_measurements(tmp_path, sample):
    raw, feed, native = sample
    path = tmp_path / "archive"
    pin = observations.seal(path, raw, feed, native=iter(native))
    assert pin == observations.seal(tmp_path / "again", raw, feed, native=native)
    with pytest.raises(FileExistsError):
        observations.seal(path, raw, feed)
    native[0]["detections"].clear()
    rows = list(observations.frames(path, pin))
    assert [r["video_pts_ms"] for r in rows] == [1, 2, 3, 4]
    assert [r["sampled"] for r in rows] == [True, False, True, True]
    assert [r["view_valid"] for r in rows] == [True, True, True, False]
    assert rows[1]["killfeed_events"] == feed["events"]
    assert rows[2]["hud_states"] == raw["route_hud"]
    assert all("position" not in r and "players" not in r for r in rows)
    d, = rows[0]["detections"]
    assert d["agent_probabilities"] == {"omen": .7, "non_player": .3}
    assert d["team_probabilities"]["red"] == .2
    assert d["readability"] == .62 and d["visibility"] is None
    assert d["identity_candidates"] == {"u": .56}
    assert d["video_pts_ms"] == 1 and d["detection_id"] == "a"
    d["agent_probabilities"].clear()
    assert next(observations.frames(path, pin))["detections"][0]["agent_probabilities"]["omen"] == .7
    source, events, meta = observations.solver_input(path, pin)
    assert meta["pre_binding"] and (meta["valid_samples"], meta["detections"]) == (2, 1)
    assert raw == source and feed == events
    source["frames"][0]["players"][0]["position"] = [99, 99]
    events["events"].clear()
    assert observations.solver_input(path, pin) == (raw, feed, meta)


def test_legacy_capture_does_not_invent_probabilities_or_read_recovery(tmp_path, sample):
    raw, feed, _ = sample
    initial = encode(raw)
    context = dict(schema="trajectory-evidence-1", source={"map_id": "m"}, colors={"round_uid": "r"},
                   round_uid="r", raw_sha256=hashlib.sha256(initial).hexdigest(), feed=feed,
                   pins={"media_sha256": "media"})
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "initial.json.gz").write_bytes(gzip.compress(initial))
    (evidence / "context.json").write_bytes(encode(context))
    (tmp_path / "raw.json").write_bytes(b"intentionally not a valid detector archive")
    path = tmp_path / "out"
    digest = hashlib.sha256(encode(context)).hexdigest()
    pin = observations.seal_capture(tmp_path, path, digest)
    original = json.loads(initial)
    assert _observation_input(path, pin, digest, context, original) == raw
    assert original == json.loads(initial)
    with pytest.raises(ValueError, match="capture disagree"):
        _observation_input(path, pin, "another capture", context, original)
    with pytest.raises(ValueError, match="original measurements"):
        _observation_input(path, pin, digest, context, dict(original, observations=[]))
    d, = next(observations.frames(path, pin))["detections"]
    assert d["agent_probabilities"] is d["team_probabilities"] is d["readability"] is None
    assert d["identity_candidates"] == {"u": .56}
    with pytest.raises(ValueError, match="context"):
        observations.seal_capture(tmp_path, tmp_path / "bad", "bad")
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="digest"):
        next(observations.frames(path, pin))
    with pytest.raises(ValueError, match="digest"):
        observations.solver_input(path, pin)


@pytest.mark.parametrize("corruption", [
    "clock", "duplicate_frame", "duplicate_id", "extra", "missing", "moved", "wrong_round",
    "bad_pts", "bad_score", "bad_probabilities", "derived", "raw", "tracked", "mixed_feed",
    "wrong_roster", "bad_view", "misordered", "unknown_candidate", "nonfinite", "not_video",
    "wrong_checkpoint", "bad_candidate", "null_native", "trailing_null", "string_ids",
])
def test_refuse_bad_evidence_before_publication(tmp_path, sample, corruption):
    raw, feed, native = sample
    original = raw["observations"][0]["detections"][0]
    if corruption == "clock":
        native[0]["video_ms"] += .001
    elif corruption == "duplicate_frame":
        raw["frames"].append(copy.deepcopy(raw["frames"][-1]))
    elif corruption == "string_ids":
        raw["frames"][0]["players"][0]["observation_ids"] = "a"
    elif corruption == "duplicate_id":
        raw["observations"][1]["detections"].append(original)
        native[1]["detections"].append(native[0]["detections"][0])
    elif corruption == "extra":
        native.append(native[0])
    elif corruption == "null_native":
        native[0]["detections"][0] = None
    elif corruption == "trailing_null":
        native.append(None)
    elif corruption == "missing":
        native.pop()
    elif corruption == "moved":
        native[0]["detections"][0]["center_px"][0] += .1
    elif corruption == "wrong_round":
        raw["frames"][1]["round_uid"] = "other"
    elif corruption == "bad_pts":
        feed["events"][0]["video_ms"] = 2.5
    elif corruption == "bad_score":
        original["detector_score"] = 1.1
    elif corruption == "bad_probabilities":
        native[0]["detections"][0]["portrait"]["identity_probabilities"] = {"x": .8}
    elif corruption == "derived":
        original["detection_id"] = "last-portrait:p"
    elif corruption == "raw":
        raw["killfeed_evidence"] = {}
    elif corruption == "tracked":
        raw["frames"][0]["players"][0]["position_source"] = "tracked"
    elif corruption == "mixed_feed":
        feed["asset_id"] = "unrelated"
    elif corruption == "wrong_roster":
        raw["frames"][0]["players"].clear()
    elif corruption == "bad_view":
        raw["frames"][0]["validity"]["cut"] = True
    elif corruption == "misordered":
        raw["observations"].reverse()
    elif corruption == "unknown_candidate":
        original["visual_identity_scores"]["x"] = 1
    elif corruption == "nonfinite":
        original["center_px"] = [float("inf"), .1]
    elif corruption == "not_video":
        raw["provenance"]["matched_replay_positions_used"] = True
    elif corruption == "wrong_checkpoint":
        raw["provenance"]["agent_sha256"] = "expected"
        native[0]["detections"][0]["portrait"]["checkpoint_sha256"] = "wrong"
    elif corruption == "bad_candidate":
        original["visual_identity_scores"]["u"] = -1
    path = tmp_path / "archive"
    with pytest.raises(ValueError):
        observations.seal(path, raw, feed, native=native)
    assert not path.exists() and not list(tmp_path.iterdir())


def test_pinned_visibility_joins_without_replacing_measurements(tmp_path, sample):
    raw, feed, native = sample
    source, side = tmp_path / "observations", tmp_path / "side"
    pin = observations.seal(source, raw, feed, native=native)
    row = dict(detection_id="a", video_pts_ms=1,
               visibility=dict(clear=.1, partial=.6, severe=.2, no_portrait=.1),
               readability=dict(readable=.25, unreadable=.75))
    head = "f" * 64
    receipt = visibility.seal(side, source, pin, (row,), model_sha256=head)
    assert receipt == visibility.seal(tmp_path / "copy", source, pin, iter([row]), model_sha256=head)
    with pytest.raises(FileExistsError):
        visibility.seal(side, source, pin, [row], model_sha256=head)
    frames = list(visibility.frames(source, pin, side, receipt))
    before = list(observations.frames(source, pin))
    assert len(frames) == 4 and frames[1:] == before[1:]
    det = frames[0]["detections"][0]
    assert before[0]["detections"][0]["visibility"] is None
    assert det["visibility"] == "partial"
    assert det["visibility_probabilities"] == row["visibility"]
    assert det["auxiliary_readability_probabilities"] == row["readability"]
    assert det["visibility_model_sha256"] == head
    assert det["readability"] == .62
    assert det["center_px"] == [8, 7] and det["center_plot"] == [5, 4]
    det["visibility_probabilities"].clear()
    assert next(visibility.frames(source, pin, side, receipt))["detections"][0]["visibility"] == "partial"
    assert list(observations.frames(source, pin)) == before
    raw["frames"][1]["players"][0]["life_state"] = "unknown"
    other = observations.seal(tmp_path / "other", raw, feed, native=native)
    with pytest.raises(ValueError, match="another observation"):
        list(visibility.frames(tmp_path / "other", other, side, receipt))
    side.write_bytes(side.read_bytes() + b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        list(visibility.frames(source, pin, side, receipt))


def test_visibility_accepts_explicit_unknown_but_rejects_shifted_or_invalid_heads(tmp_path, sample):
    source = tmp_path / "observations"
    raw, feed, native = sample
    pin = observations.seal(source, raw, feed, native=native)
    row = dict(detection_id="a", video_pts_ms=1, visibility=None, readability=None)
    tie = dict(clear=.5, partial=.5, severe=0, no_portrait=0)
    for index, values in enumerate([row, dict(row, visibility=tie)]):
        path = tmp_path / f"measurement-{index}"
        receipt = visibility.seal(path, source, pin, [values], model_sha256="b" * 64)
        data = next(visibility.frames(source, pin, path, receipt))["detections"][0]
        assert data["visibility"] is None and data["visibility_probabilities"] == values["visibility"]
    bad = [
        [], [row, row], [row, None], [dict(row, detection_id="b")],
        [dict(row, video_pts_ms=True)], [dict(row, video_pts_ms=2)],
        [dict(row, visibility=dict(tie, severe=float("nan")))],
        [dict(row, visibility=dict(tie, partial=1))],
        [dict(row, readability={"yes": 1})],
        [dict(row, readability={"readable": 2, "unreadable": -1})],
        [dict(row, center_px=[9, 10])],
    ]
    failed = tmp_path / "failed"
    for rows in bad:
        with pytest.raises(ValueError):
            visibility.seal(failed, source, pin, rows, model_sha256="0" * 64)
        assert not failed.exists()
    with pytest.raises(ValueError, match="digest"):
        visibility.seal(failed, source, pin, [row], model_sha256="not-a-model-pin")
