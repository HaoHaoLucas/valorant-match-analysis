"""Checks for offline timing, displayed HUD and static map diagnostics."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from experiments.trajectory_corridor import perception_hud as hud
from experiments.trajectory_corridor.perception_registration import (
    outline_displacements,
)
from experiments.trajectory_corridor.perception_timing import (
    anchor_distance,
    held_out_banners,
    state_changes,
)
from src.vod_enrichment.trajectory_banner_clock import Banner, BannerEvidence
from src.vod_enrichment.trajectory_clock import ClockPolicy
from src.vod_enrichment.trajectory_countdown import CountdownFit, ObservedClock


def _record(rows):
    events, banners = [], []
    for i, (t, pid, offset) in enumerate(rows):
        events.append(dict(type="kill", targetId=pid, t=t))
        if offset is None:
            continue
        pts = t + 1100 + offset
        banners.append(
            Banner(
                player_uid=f"7-m1-{pid}",
                event_indices=(i,),
                anchor_index=i,
                original_ms=pts + 200,
                first_read_ms=pts + 200,
                confirmation_ms=pts + 300,
                last_seen_ms=pts + 500,
                previous_ms=pts - 33,
                onset_ms=pts,
                reason=None,
            )
        )
    evidence = BannerEvidence("digest", "asset", "7-m1-r004", tuple(banners))
    observed = ObservedClock(
        "digest",
        "7-m1-r004",
        CountdownFit(31000, ()),
        ClockPolicy(latency_ms=100),
        tuple((b.player_uid, b.onset_ms) for b in banners),
        frozenset(),
        (),
        (31000, 80000),
    )
    return dict(roundNum=4, freezetimeEndT=30000, events=events), evidence, observed


def test_group_exclusion_removes_simultaneous_and_repeat_victims():
    args = _record(
        [
            (34000, 1, 50),
            (34000, 2, 50),
            (36000, 3, 0),
            (39000, 1, 0),
            (40000, 4, 0),
            (43000, 5, None),
        ]
    )
    original = deepcopy(args)
    rows = list(held_out_banners(*args))
    assert len(rows) == 6
    for row in rows[:2]:
        assert row["excluded"] == ["1", "2"]
        assert row["anchors"] == [36000, 40000]
        assert row["region"] == "prefix" and row["nearest_ms"] == 2000
        assert row["error_ms"] == 50 and row["prediction_ms"] == 35000
    assert rows[-1]["target_reason"] == "unmatched_lifetimes"
    assert rows[-1]["error_ms"] is None
    assert original == args


def test_group_exclusion_cannot_leak_an_equal_native_onset():
    args = _record([(33000, 1, 0), (34000, 2, 0), (34020, 3, -20), (36500, 4, 0)])
    row = list(held_out_banners(*args))[1]
    assert row["excluded"] == ["2", "3"]
    assert row["nearest_ms"] == 1000 and row["span_ms"] == 3500
    assert row["region"] == "interior"
    assert list(held_out_banners(*args, radius_ms=1000))[1]["error_ms"] is None


def test_radius_never_turns_a_failed_fit_into_a_zero_error():
    args = _record([(34000, 1, 0), (35000, 2, 0), (48000, 3, 0)])
    rows = list(held_out_banners(*args, radius_ms=1000))
    assert rows[0]["fit_reason"] == "insufficient_unique_victims"
    assert rows[0]["region"] == "unsupported"
    assert rows[0]["prediction_ms"] is rows[0]["error_ms"] is None
    assert rows[-1]["region"] == "suffix" and rows[-1]["error_ms"] == 0
    assert anchor_distance([10, 20], 20) == dict(
        region="anchor", nearest_ms=0, span_ms=0
    )
    assert anchor_distance([], 123)["nearest_ms"] is None
    with pytest.raises(ValueError, match="Negative"):
        list(held_out_banners(*args, radius_ms=-1))


def test_full_clock_veto_and_identity_mismatch_survive():
    rnd, evidence, observed = _record([(34000, 1, 0), (35000, 2, 0), (48000, 3, 0)])
    with pytest.raises(ValueError, match="rejected"):
        list(
            held_out_banners(
                rnd, evidence, replace(observed, timer=CountdownFit(33000, ()))
            )
        )
    with pytest.raises(ValueError, match="round"):
        list(held_out_banners(dict(rnd, roundNum=5), evidence, observed))
    rnd["events"].append(rnd["events"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        list(held_out_banners(rnd, evidence, observed))


def test_state_flags_cannot_certify_a_revival_alone():
    states = [dict(t=0, alive=True), dict(t=100, alive=False), dict(t=300, alive=True)]
    rnd = dict(
        playerStates={"1": states, "2": states},
        events=[
            dict(type="kill", t=100, targetId=2),
            dict(type="snapshot", t=200, actorId=1),
            dict(type="snapshot", t=500, actorId=2),
        ],
    )
    d1, r1, d2, r2 = state_changes(rnd)
    assert d1["later_snapshots"] == 1 and not d1["kill_at_t"]
    assert r1["prior_kill"] is None
    assert d2["kill_at_t"] and r2["prior_kill"] == 100 and r2["later_snapshots"] == 1
    states.append(dict(t=100, alive=True))
    assert [q["kind"] for q in state_changes(rnd)] == ["unknown", "unknown"]


def test_static_outline_measures_motion_and_retains_rejections():
    mask = (np.random.default_rng(7).random((160, 160)) > 0.94).astype(np.float32)
    shifted = np.roll(mask, (-2, 3), axis=(0, 1))
    image = np.repeat((shifted[:, :, None] * 255).astype(np.uint8), 3, axis=2)
    result = outline_displacements(image, mask)
    for q in [result["global_match"], *result["quadrants"]]:
        assert q["reason"] is None
        assert (q["dx_px"], q["dy_px"]) == pytest.approx((3, -2), abs=0.05)
    assert (
        outline_displacements(image, mask * 0)["global_match"]["reason"] == "no_outline"
    )
    assert outline_displacements(image * 0, mask)["global_match"]["reason"]
    assert (
        outline_displacements(image, mask, radius=3)["global_match"]["reason"]
        == "search_boundary"
    )
    with pytest.raises(ValueError, match="radius"):
        outline_displacements(image, mask, radius=50)
    with pytest.raises(ValueError, match="finite"):
        outline_displacements(image, mask * np.nan)


def _source():
    return dict(
        map_id="7-m1",
        hud_card_profile="name_over_hp",
        intervals={"4": [0, 120]},
        roster=[dict(player_uid=f"7-m1-{i}") for i in range(10)],
        name_templates=[
            dict(rect=[95, 580, 130, 20], shape=[20, 130], white_pixels=[0])
            for _ in range(10)
        ],
        registration=dict(native_size=[64, 48]),
    )


def test_grey_is_only_a_cue_and_names_are_required(monkeypatch):
    source = _source()
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(
        hud,
        "name_visible",
        lambda image, template: template is source["name_templates"][0],
    )
    monkeypatch.setattr(hud, "_compact_card", lambda *args: ("gray_portrait", None))
    slots = hud.compact_hud_slots(image, source)
    assert slots[0]["card"] == "gray_portrait" and slots[0]["life"] == "unknown"
    assert slots[1]["card"] is None and not slots[1]["named"]
    monkeypatch.setattr(
        hud,
        "_compact_card",
        lambda *args: ("living_bar", np.full((5, 40, 3), (0, 0, 220), dtype=np.uint8)),
    )
    assert hud.compact_hud_slots(image, source)[0]["life"] == "alive"
    with pytest.raises(ValueError, match="layout"):
        hud.compact_hud_slots(image, dict(source, hud_card_profile="standard"))
    with pytest.raises(ValueError, match="distinct"):
        hud.compact_hud_slots(image, dict(source, roster=source["roster"][:5]))


@pytest.fixture
def clip(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mkv"
    with av.open(str(path), mode="w") as writer:
        stream = writer.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(4):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((48, 64, 3), np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    digest = sha256(path.read_bytes()).hexdigest()
    source = dict(_source(), media_path=str(path), media_sha256=digest)
    config = tmp_path / "capture.json"
    config.write_text(json.dumps(dict(sources={"7-m1": source})), encoding="utf-8")
    origin = dict(media_sha256=digest, matched_replay_positions_used=False)
    rid = "7-m1-r004"
    raw = dict(
        frames=[
            dict(round_uid=rid, video_ms=t, view_valid=True) for t in (0, 40, 80, 120)
        ],
        route_hud=[dict(round_uid=rid, video_ms=40, hud_life=dict(slots=[]))],
        mode="video_only",
        map_uid="7-m1",
        roster=source["roster"],
        provenance=dict(
            **origin,
            timeline_producer=dict(**origin, life_source="named_health_bar"),
            upstream=dict(config_sha256=sha256(config.read_bytes()).hexdigest()),
        ),
    )
    return raw, config


def test_video_decoder_checks_unsampled_native_timestamps_and_sha(clip):
    raw, config = clip
    ((sample, image),) = hud.native_hud_samples(raw, config)
    assert image.shape == (48, 64, 3)
    assert sample["video_ms"] == 40 and sample["names_match"]
    raw["frames"][2]["video_ms"] = 81
    with pytest.raises(ValueError, match="timeline"):
        list(hud.native_hud_samples(raw, config))
    raw["frames"][2]["video_ms"] = 80
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration"):
        list(hud.native_hud_samples(raw, config))


def test_hud_decoder_refuses_partial_or_vetoed_samples(clip):
    raw, config = clip
    raw["route_hud"].append(deepcopy(raw["route_hud"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        list(hud.native_hud_samples(raw, config))
    raw["route_hud"].pop()
    raw["broadcast_replay_intervals_ms"] = [[10, 60]]
    with pytest.raises(ValueError, match="valid image"):
        list(hud.native_hud_samples(raw, config))
    raw["broadcast_replay_intervals_ms"] = []
    raw["frames"][1]["validity"] = {"cut": True}
    with pytest.raises(ValueError, match="valid image"):
        list(hud.native_hud_samples(raw, config))
    raw["provenance"]["timeline_producer"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="Unmatched"):
        list(hud.native_hud_samples(raw, config))
