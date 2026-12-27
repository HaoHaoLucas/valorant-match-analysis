"""Checks the join independently of the banner tracker or a trained identity model."""

from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
import pytest

from src.team_analysis.minimap import rib_to_broadcast_plot
from src.vod_enrichment.trajectory_compact_identity import native_square_crop

from . import native_supervision as bridge


RID = "22-m2-r006"
MID = "22-m2"
RECT = [5, 7, 100, 100]
IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)
IMAGE[::2, :50] = [150, 225, 10]
IMAGE[::2, 50:] = [15, 20, 230]


def _snapshot(t, pid, x):
    return dict(type="snapshot", t=t, actorId=pid, pos=dict(x=x, y=50))


def _reset_windows(data):
    a = data["alignment"]
    rnd = data["replay"]["rounds"][0]
    a["windows"] = list(bridge.snapshot_windows(
        data["route"]["frames"], rnd, a["sync"], a["shift_ms"], raw=data["raw"]
    ))


@pytest.fixture
def sample(tmp_path, monkeypatch):
    media = tmp_path / "input.bin"
    media.write_bytes(b"frozen media")
    digest = sha256(media.read_bytes()).hexdigest()
    roster = [dict(player_uid=f"{MID}-{i}", agent=agent, team_uid=team)
              for i, (agent, team) in enumerate([("omen", "A"), ("viper", "B"), ("sage", "B")], 1)]
    config = dict(
        media_sha256=digest, media_path=str(media), map_id=MID, map_name="ascent", roster=roster,
        avatar_diameter_px=12, crop_margin=1.1, measurement_id="native", hud_card_profile="name_over_hp",
        registration=dict(status="candidate", rect=RECT, native_size=[1280, 720],
                          homography=[[1, 0, -5], [0, 1, -7], [0, 0, 1]]),
    )
    path = tmp_path / "input.json"
    path.write_text(json.dumps(dict(sources={MID: config})), encoding="utf-8")
    provenance = dict(media_sha256=digest, matched_replay_positions_used=False,
                      upstream=dict(config_sha256=sha256(path.read_bytes()).hexdigest()))
    frames = [dict(video_ms=t, round_uid=RID, view_valid=True, players=[]) for t in range(0, 121, 40)]
    raw = dict(mode="video_only", map_uid=MID, asset_id="source", roster=roster,
               frames=frames, provenance=provenance, avatar_diameter_px=12)
    route = deepcopy(raw)
    route["provenance"] = dict(engine="v2_offline_assignment", video_recovery=dict(pipeline="v2"),
                               upstream=deepcopy(provenance))
    events = [
        dict(type="kill", t=1900, targetId=3),
        _snapshot(2000, 1, 15), _snapshot(2000, 2, 78),
        _snapshot(2040, 1, 17), _snapshot(2040, 2, 82),
        dict(type="kill", t=2100, targetId=1),
    ]
    rnd = dict(roundNum=6, freezetimeEndT=1500, events=events,
               playerStates={str(i): [dict(t=0, alive=True)] for i in range(1, 4)})
    bounds = {"min": dict(x=0, y=0), "max": dict(x=100, y=100)}
    replay = dict(map="ascent", bounds=bounds, rounds=[rnd],
                  roster={str(i): dict(team=p["team_uid"]) for i, p in enumerate(roster, 1)},
                  agents={str(i): p["agent"] for i, p in enumerate(roster, 1)})
    xy = rib_to_broadcast_plot(15, 50, bounds, "ascent")
    raw["observations"] = [dict(round_uid=RID, video_ms=40, view_valid=True, roi_px=RECT, detections=[
        dict(detection_id="x", center_px=xy, detector_score=0.9, visual_identity_scores={"other": 1}),
    ])]
    bindings = {c: dict(team_uid=uid, method="offline_round_named_hud") for c, uid in (("teal", "A"), ("red", "B"))}
    raw["hud_mapping"] = dict(round_uid=RID, reference_labels_read=False,
                              intervals=[dict(round_uid=RID, status="resolved", start_ms=0, end_ms=120,
                                              mapping=bindings)])
    audit = dict(inliers=2, pairs=2, feed_offset_ms=-1860, latency_ms=100, max_residual_ms=0, reason=None)
    alignment = dict(round_uid=RID, media_sha256=digest, shift_ms=0, timer=dict(reason=None), audit=audit,
                     routes_sha256=sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest(),
                     sync=dict(first=1900, last=2100, offset=-1960, pairs=2, inliers=2))
    result = dict(raw=raw, route=route, replay=replay, alignment=alignment,
                  reference_map_id=MID, config_path=path)
    _reset_windows(result)
    monkeypatch.setattr(bridge, "_native_images",
                        lambda path, reg, windows: (IMAGE if w["view_valid"] else None for w in windows))
    return result


def _run(sample, **kwargs):
    return list(bridge.native_supervision_frames(**sample, **kwargs))


def test_raw_snapshot_centers_and_weak_targets_survive_json_roundtrip(sample):
    original = deepcopy(sample)
    rows = _run(sample)
    assert original == sample
    sample["alignment"] = json.loads(json.dumps(sample["alignment"]))
    assert _run(sample, t=2000) == rows[:1]
    a, b = rows
    assert a["roi_sha256"] == sha256(IMAGE.tobytes()).hexdigest()
    assert a["routes_sha256"] == sample["alignment"]["routes_sha256"]
    assert a["config_sha256"] == sha256(sample["config_path"].read_bytes()).hexdigest()
    assert a["registration_status"] == "candidate" and a["weak_layout_supported"]
    assert a["window"]["event_indices"] == [1, 2] and a["window"]["pts"] == 40
    p, q = a["slots"]
    assert p["pos"] == {"x": 15, "y": 50} and p["event_index"] == 1
    assert (p["x"], p["y"]) == pytest.approx(rib_to_broadcast_plot(15, 50, sample["replay"]["bounds"], "ascent"))
    assert p["identity_source"] == q["identity_source"] == "rib_isolated_weak"
    assert p["detection_id"] == "x" and p["identity_target"] == MID + "-1"
    assert not b["has_observation"] and all(not slot["negative_supervision"] for slot in b["slots"])


def _native_reviews(sample):
    center = sample["raw"]["observations"][0]["detections"][0]["center_px"]
    crop, _ = native_square_crop(IMAGE, center, avatar_diameter_px=12, measurement_id="native")
    return [dict(detection_id="x", pts=40, agent="omen", team_color="teal", status="readable",
                 crop_sha256=sha256(crop.tobytes()).hexdigest(), reader=name) for name in ("A", "B")]


def test_bound_native_reviews_are_distinct_from_weak_evidence(sample):
    reads = _native_reviews(sample)
    assert not _run(sample, reviews=reads[:1])[0]["slots"][0]["identity_weight"]
    row = _run(sample, reviews=reads)[0]
    assert row["slots"][0]["identity_source"] == "review_agreement"
    assert row["reviews"][0]["readers"] == ["A", "B"]
    with pytest.raises(ValueError, match="Review outside"):
        _run(sample, t=2040, reviews=reads)
    reads[1]["crop_sha256"] = "changed"
    with pytest.raises(ValueError, match="Stale review"):
        _run(sample, reviews=reads)


@pytest.mark.parametrize("reviewed", [False, True])
@pytest.mark.parametrize("case", ["death", "death_on_frame", "return", "second_life", "unknown"])
def test_native_frame_must_still_show_the_same_life(sample, reviewed, case):
    data = sample["alignment"]
    # PTS 40 corresponds to 2015 or 1985. The original snapshot stays at 2000.
    shift = 15 if case in ("return", "unknown") else -15
    data["sync"]["offset"] += shift
    data["audit"]["feed_offset_ms"] += shift
    rnd = sample["replay"]["rounds"][0]
    rnd["events"][-1]["targetId"] = 2
    if case in ("return", "unknown"):
        # The earlier video frame predates a revival or a known state.
        rnd["playerStates"]["1"] = [dict(t=0, alive=False if case == "return" else None),
                                    dict(t=1990, alive=True)]
    else:
        death = 2015 if case == "death_on_frame" else 2005
        rnd["events"].insert(3, dict(type="kill", targetId=1, t=death))
        if case == "second_life":
            rnd["playerStates"]["1"].append(dict(t=2010, alive=True))
    _reset_windows(sample)
    row, = _run(sample, t=2000, reviews=_native_reviews(sample) if reviewed else ())
    p, q = row["slots"]
    assert p["pts"] == 40 and p["t"] == 2000 and p["event_index"] == 1
    assert p["pos"] == rnd["events"][1]["pos"]
    assert p["ignore_reason"] == "life_boundary" and p["identity_target"] is None
    assert not p["identity_weight"] and not p["negative_supervision"]
    assert q["identity_weight"] == 1 and q["ignore_reason"] is None
    if reviewed:
        assert row["reviews"][0]["ignore_reason"] == "life_boundary"


def test_life_check_includes_intermediate_uncertainty_but_not_future_changes():
    assert bridge._same_life([(0, True), (2001, False)], 2000, 1980)
    assert not bridge._same_life([(0, True), (1990, None), (1995, True)], 2000, 1980)
    assert not bridge._same_life([(1990, True)], 2000, 1980)


def test_phase_changes_frame_selection_but_life_uses_the_event_clock(sample):
    data = sample["alignment"]
    data["sync"]["offset"] = -1400
    data["audit"]["feed_offset_ms"] = -1300
    data["shift_ms"] = -40
    for bundle in (sample["raw"], sample["route"]):
        bundle["frames"] = [dict(bundle["frames"][0], video_ms=t) for t in range(0, 1201, 40)]
    sample["raw"]["observations"][0]["video_ms"] = 560
    sample["raw"]["hud_mapping"]["intervals"][0]["end_ms"] = 1200
    sample["replay"]["rounds"][0]["playerStates"]["1"] = [
        dict(t=0, alive=False), dict(t=1985, alive=True),
    ]
    _replace_config(sample)
    _reset_windows(sample)
    first, second = _run(sample)
    # Zero nearest-frame error, but the selected image predates the return.
    assert first["window"]["pts"] == 560 and first["window"]["dt"] == 0
    assert first["slots"][0]["ignore_reason"] == "life_boundary"
    assert first["slots"][1]["identity_weight"] == second["slots"][0]["identity_weight"] == 1


def test_kills_win_exact_ties_and_an_explicit_return_starts_a_new_life(sample):
    rnd = sample["replay"]["rounds"][0]
    rnd["playerStates"]["1"].extend([dict(t=2000, alive=True), dict(t=2030, alive=True)])
    rnd["events"].append(dict(type="kill", targetId=1, t=2000))
    a, b = _run(sample)
    assert a["excluded_snapshot_pids"] == ["1"] and len(a["slots"]) == 1
    assert not a["slots"][0]["identity_weight"]
    assert len(b["slots"]) == 2 and b["slots"][0]["identity_weight"]


def test_missing_state_or_snapshot_cannot_become_a_negative(sample):
    rnd = sample["replay"]["rounds"][0]
    rnd["playerStates"]["2"] = [dict(t=2020, alive=True)]
    rnd["events"].pop(4)
    _reset_windows(sample)
    first, second = _run(sample)
    assert first["unknown_life"] == ["2"] and second["missing_alive"] == ["2"]
    assert all(not slot["negative_supervision"] and not slot["identity_weight"]
               for row in (first, second) for slot in row["slots"])


@pytest.mark.parametrize("flag", ["cut", "broadcast_replay"])
def test_no_alternative_frame_for_hidden_source(sample, flag):
    sample["raw"]["frames"][1][flag] = True
    _reset_windows(sample)
    a, b = _run(sample)
    assert not a["window"]["view_valid"] and a["roi_sha256"] is None
    assert not any(x["identity_weight"] for x in a["slots"])
    assert b["window"]["view_valid"] and b["roi_sha256"]


def test_casualty_only_observation_never_becomes_a_detection(sample):
    obs = sample["raw"]["observations"][0]
    del obs["roi_px"]
    with pytest.raises(ValueError, match="observation ROI"):
        _run(sample)
    del obs["detections"][0]["detector_score"]
    first = _run(sample)[0]
    assert not first["has_observation"] and not first["slots"][0]["detection_id"]
    sample["raw"]["hud_mapping"]["intervals"][0]["mapping"]["red"]["method"] = "unique_portraits"
    assert not any(slot["identity_target"] for slot in _run(sample)[0]["slots"])


@pytest.mark.parametrize("flags", [
    dict(view_valid=False), dict(cut=True), dict(validity=dict(broadcast_replay=True)),
    dict(validity=dict(layout_valid=False)), dict(clock_span_kind="replay"),
])
@pytest.mark.parametrize("detector", [False, True])
def test_unregistered_casualty_witness_still_vetoes_an_invalid_frame(sample, flags, detector):
    observations = sample["raw"]["observations"]
    witness = dict(observations[0], roi_px=None, detections=[])
    witness.update(flags)
    votes = _native_reviews(sample) if detector else ()
    observations[:] = [witness, *observations] if detector else [witness]
    first, second = _run(sample, reviews=votes)
    assert first["window"]["view_valid"] and not first["view_valid"]
    assert first["has_observation"] is detector
    assert {s["ignore_reason"] for s in first["slots"]} == {"invalid_view"}
    assert all(not s["identity_weight"] and not s["negative_supervision"] for s in first["slots"])
    assert second["view_valid"] and all(s["identity_weight"] for s in second["slots"])
    if detector:
        assert first["reviews"][0]["ignore_reason"] == "invalid_view"


def test_invalid_detection_view_mutes_even_an_otherwise_valid_window(sample):
    sample["raw"]["observations"][0]["registration_valid"] = False
    first = _run(sample)[0]
    assert first["window"]["view_valid"] and not first["view_valid"]
    assert {s["ignore_reason"] for s in first["slots"]} == {"invalid_view"}


def _replace_config(sample, **changes):
    path = sample["config_path"]
    data = json.loads(path.read_bytes())
    data["sources"][MID].update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    sample["raw"]["provenance"]["upstream"]["config_sha256"] = sha256(path.read_bytes()).hexdigest()
    sample["route"]["provenance"]["upstream"] = deepcopy(sample["raw"]["provenance"])
    route_bytes = json.dumps(sample["route"], separators=(",", ":")).encode()
    sample["alignment"]["routes_sha256"] = sha256(route_bytes).hexdigest()


@pytest.mark.parametrize("restricted", ["raw", "route", "source", "round", "all"])
def test_identity_requires_full_observer_view_in_every_artifact(sample, restricted):
    for key in ("raw", "route"):
        if restricted in (key, "all"):
            sample[key]["minimap_team_uid"] = "A"
    _replace_config(sample, minimap_team_uid="A" if restricted in ("source", "all") else None,
                    round_layouts={"6": {"minimap_team_uid": "B"}} if restricted == "round" else {})
    with pytest.raises(ValueError, match="full observer"):
        _run(sample)


def test_current_round_registration_and_crop_override_map_defaults(sample):
    reg = json.loads(sample["config_path"].read_bytes())["sources"][MID]["registration"]
    reg["homography"][0][2] += 2.5
    before = _run(sample)[0]["slots"][0]
    _replace_config(sample, minimap_team_uid="A", round_layouts={
        "5": {"registration": None},
        "6": {"registration": reg, "crop_margin": 1.3, "minimap_team_uid": None},
    })
    row = _run(sample)[0]
    after = row["slots"][0]
    assert after["pos"] == before["pos"] and after["x"] == pytest.approx(before["x"] - 2.5)
    assert not row["weak_layout_supported"] and not any(s["identity_weight"] for s in row["slots"])
    _replace_config(sample, round_layouts={"6": {"media_path": "unrelated"}})
    with pytest.raises(ValueError, match="round layout"):
        _run(sample)


@pytest.mark.parametrize("reg", [
    None, {"status": "rejected"}, {"status": "candidate", "homography": [[0, 0, 0]] * 3},
])
def test_missing_or_singular_registration_cannot_support_targets(sample, reg):
    _replace_config(sample, registration=reg)
    with pytest.raises(ValueError, match="registration"):
        _run(sample)


def test_unmeasured_layout_never_inherits_fixed_pixel_weak_support(sample):
    _replace_config(sample, hud_card_profile="different")
    first = _run(sample)[0]
    assert not first["weak_layout_supported"]
    assert all(not s["identity_weight"] and not s["negative_supervision"] for s in first["slots"])


@pytest.mark.parametrize("path,value", [
    (("alignment", "media_sha256"), "other"),
    (("alignment", "round_uid"), "99-m2-r006"),
    (("alignment", "audit", "reason"), "rejected"),
    (("alignment", "timer", "reason"), "no_timer"),
    (("alignment", "sync", "first"), 1800),
    (("alignment", "sync", "offset"), 22),
    (("alignment", "windows", 0, "event_indices"), [2, 1]),
    (("alignment", "windows", 0, "pts"), 80),
    (("alignment", "windows", 0, "target_ms"), 43),
    (("alignment", "windows", 0, "strict"), False),
    (("replay", "agents", "1"), "sage"),
    (("reference_map_id",), "99-m2"),
    (("raw", "observations", 0, "round_uid"), "22-m2-r005"),
    (("route", "frames", 0, "view_valid"), False),
])
def test_mutated_capture_cannot_reuse_frozen_alignment(sample, path, value):
    row = sample
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = value
    with pytest.raises(ValueError):
        _run(sample)


def test_media_and_config_are_checked_by_bytes(sample, tmp_path):
    other = tmp_path / "elsewhere.bin"
    other.write_bytes(b"other")
    with pytest.raises(ValueError, match="video"):
        _run(sample, media_path=other)
    other.write_bytes(b"frozen media")
    assert len(_run(sample, media_path=other)) == 2
    sample["config_path"].write_bytes(b"{}")
    with pytest.raises(ValueError, match="Config"):
        _run(sample)


def test_native_decode_requires_consecutive_original_frames(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "native.mkv"
    with av.open(str(path), "w") as stream:
        track = stream.add_stream("ffv1", rate=25)
        track.width, track.height, track.pix_fmt = 64, 48, "bgr0"
        for i in range(3):
            pixels = np.zeros((48, 64, 3), dtype=np.uint8)
            pixels[6:30, 4:26] = [5, i * 60, 150]
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = i
            for packet in track.encode(frame):
                stream.mux(packet)
        for packet in track.encode(None):
            stream.mux(packet)
    reg = dict(native_size=[64, 48], rect=[4, 6, 22, 24])
    windows = [dict(bracket_ms=(0, 40), pts=0, view_valid=True),
               dict(view_valid=False), dict(bracket_ms=(40, 80), pts=80, view_valid=True)]
    a, hidden, b = bridge._native_images(path, reg, windows)
    assert hidden is None and a.shape == b.shape == (24, 22, 3)
    assert (a == [5, 0, 150]).all() and (b == [5, 120, 150]).all()
    with pytest.raises(ValueError, match="consecutive"):
        list(bridge._native_images(path, reg, [dict(windows[-1], bracket_ms=(0, 80))]))
    with pytest.raises(ValueError, match="incompatible"):
        list(bridge._native_images(path, dict(reg, native_size=[65, 48]), windows))
