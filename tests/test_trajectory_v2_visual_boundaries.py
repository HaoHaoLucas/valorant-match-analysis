from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_appearance as appearance
from src.vod_enrichment import trajectory_v2_relocations as movement
from src.vod_enrichment import trajectory_v2_omen as omen
from src.vod_enrichment.trajectory_mirror_candidates import mirror_candidates
from src.vod_enrichment.trajectory_v2 import recover
from src.vod_enrichment.trajectory_v2_life import guard_unknown_positions
from test_trajectory_v2 import clip


def spatial_clip():
    raw = clip([[(10, {"a": 1}), (40, {"b": 1})] for _ in range(20)])
    for f in raw["frames"][2:5]:
        f["players"][0]["life_state"] = "dead"
    for ob in raw["observations"][5:10]:
        ob["detections"] = []
    return recover(raw)


def test_brief_dead_then_unknown_waits_for_the_first_sustained_return():
    r = spatial_clip()
    before = deepcopy(r)
    assert guard_unknown_positions(r) == 5
    for i, (frame, old) in enumerate(zip(r["frames"], before["frames"])):
        p, other = frame["players"]
        assert other == old["players"][1]
        assert p["life_state"] == old["players"][0]["life_state"]
        if 5 <= i < 10:
            assert p["position"] is None and not p["observation_ids"]
        else:
            assert p["position"] == old["players"][0]["position"]
    assert r["frames"][10]["players"][0]["break_before"]


def test_one_bad_frame_does_not_remove_a_living_occluded_player():
    r = spatial_clip()
    for f in r["frames"][2:4]:
        f["players"][0]["life_state"] = "unknown"
    assert guard_unknown_positions(r) == 0


def test_living_hud_releases_position_without_a_visible_portrait():
    r = spatial_clip()
    r["frames"][7]["players"][0]["life_state"] = "alive"
    assert guard_unknown_positions(r) == 2
    assert r["frames"][7]["players"][0]["position"] is not None


def test_pending_unknown_cannot_regain_mirror_candidates():
    raw = clip([[(10, {})] for _ in range(6)])
    for f in raw["frames"][:3]:
        f["players"][0]["life_state"] = "dead"
    routes = recover(raw)
    for ob, frame in zip(raw["observations"], routes["frames"]):
        ob["detections"][0]["mirror_candidate"] = dict(
            color="red", agent="omen", uids=["a", "b"]
        )
        for p in frame["players"]:
            p.update(position=None, position_source=None, identity_status="unassigned")
        frame["players"][1]["life_state"] = "alive"
    # Also clear candidate evidence if a previous stage supplied it.
    routes["frames"][3]["players"][0]["position_candidates"] = [{"track_id": "old"}]
    routes["frames"][5]["players"][0]["life_state"] = "alive"
    assert guard_unknown_positions(routes) == 0
    assert mirror_candidates(raw, routes) > 0
    for frame in routes["frames"][3:5]:
        pending, living = frame["players"]
        assert pending["life_state"] == "unknown" and pending["position"] is None
        assert pending["identity_status"] == "unassigned"
        assert "identity_candidates" not in pending
        assert "position_candidates" not in pending
        assert living["identity_status"] == "ambiguous" and living["position"] is None
        assert living["position_candidates"]
        assert living["identity_candidates"] == ["b"]
        assert frame["unbound_tracks"][0]["identity_candidates"] == ["b"]
    for p in routes["frames"][5]["players"]:
        assert p["identity_status"] == "ambiguous"
        assert p["identity_candidates"] == ["a", "b"]


def switch_clip():
    raw = clip([[(10 if i < 8 else 70, {"a": 1.0})] for i in range(16)])
    raw["frames"][8:8] = [
        dict(deepcopy(raw["frames"][7]), video_ms=t) for t in (725, 750, 775)
    ]
    raw["asset_id"] = "native"
    for p in raw["roster"]:
        p["team_uid"] = p["player_uid"]
    for obs in raw["observations"]:
        d = obs["detections"][0]
        d.update(
            center_px=d["center_plot"],
            detector_score=0.95,
            visual_team_uid="a",
            visual_identity_scores=d["identity_scores"],
        )
    return raw


def pixels(source, frames, lo, hi, *args, **kwargs):
    return 9, {
        "same_portrait_score": 0.94,
        "native_switch_score_pairs": [
            [0.9, 0.1] if j < 9 else [0.1, 0.9] for j in range(lo, hi + 1)
        ],
    }


SOURCE = {
    "registration": {"homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    "avatar_diameter_px": 8,
}


@pytest.mark.parametrize(
    ("fps", "phase", "pulse", "expected"),
    [
        (30, 1, False, True), (30, 2, False, True),
        (60, 1, False, True), (60, 4, False, True),
        (30, 2, True, False), (60, 4, True, False),
        (60, 0, False, False), (60, 5, False, False),
    ],
)
def test_adjacent_15hz_detections_require_sustained_native_switch_in_bracket(
    monkeypatch, fps, phase, pulse, expected
):
    stride = fps // 15
    raw = clip([[(20 if i < 10 else 70, {"a": 1.0})] for i in range(21)])
    raw["asset_id"] = "native"
    raw["roster"][0]["team_uid"] = "team"
    times = [i * 1000 / fps for i in range(20 * stride + 1)]
    raw["frames"] = [dict(raw["frames"][0], video_ms=t) for t in times]
    for ob, t in zip(raw["observations"], times[::stride], strict=True):
        ob["video_ms"] = t
        d = ob["detections"][0]
        d.update(
            center_px=d["center_plot"],
            detector_score=1,
            visual_team_uid="team",
            visual_identity_scores={"a": 1.0},
        )
    rng = np.random.default_rng(42)
    background = rng.integers(0, 255, (60, 100, 3), dtype=np.uint8)
    face = rng.integers(0, 255, (15, 15, 3), dtype=np.uint8)
    switch = times[9 * stride + phase]

    def crops(path, rect, timestamps):
        for t in timestamps:
            image = background.copy()
            at_destination = t == switch if pulse else t >= switch
            x = 70 if at_destination else 20
            image[13:28, x - 7 : x + 8] = face
            yield t, image

    monkeypatch.setattr(appearance, "_crops_at", crops)
    source = dict(
        media_path="synthetic",
        avatar_diameter_px=16,
        registration=dict(SOURCE["registration"], rect=[0, 0, 100, 60]),
    )
    events = movement.portrait_relocations(raw, source, [])
    assert [event["video_ms"] for event in events] == ([switch] if expected else [])


def test_verified_switch_keeps_destination_measurements_inside_speed_window(
    monkeypatch,
):
    raw = switch_clip()
    monkeypatch.setattr(movement, "_native_change", pixels)
    events = movement.portrait_relocations(raw, SOURCE, [])
    assert len(events) == 1 and events[0]["video_ms"] == 750
    assert len(set(events[0]["observation_ids"])) == 4
    raw["visual_relocations"] = events
    out = recover(raw, speed_window=2000, scoring="weighted_sum")["frames"]
    assert out[7]["players"][0]["position"] == [10, 20]
    assert out[9]["players"][0]["position"] == [70, 20]
    assert out[9]["players"][0]["verified_displacement"]


@pytest.mark.parametrize(
    ("agent", "rival_index", "expected"),
    [("omen", 10, True), ("omen", 9, False), ("yoru", 10, False)],
)
def test_omen_switch_can_use_exclusive_local_frames_before_later_competition(
    monkeypatch, agent, rival_index, expected,
):
    raw = switch_clip()
    raw["roster"][0]["agent"] = agent
    observation = raw["observations"][rival_index]
    rival = dict(deepcopy(observation["detections"][0]), detection_id="rival")
    observation["detections"].append(rival)
    monkeypatch.setattr(movement, "_native_change", pixels)

    events = movement.portrait_relocations(raw, SOURCE, [])

    if expected:
        assert len(events) == 1
        assert events[0]["video_ms"] == 750
        assert events[0]["source"] == "local_native_portrait_switch"
    else:
        assert events == []


@pytest.mark.parametrize("clock_kind", ["live", "pause", "missing", "replay", "identity_conflict", "obscured_landing"])
def test_omen_gap_uses_video_landing_and_respects_nonlive_boundaries(monkeypatch, clock_kind):
    raw = switch_clip()
    raw["roster"][0]["agent"] = "omen"
    routes = recover(raw)
    frames = routes["frames"]
    origin, landing = frames[7]["players"][0], frames[11]["players"][0]
    for endpoint, index in ((origin, 7), (landing, 8)):
        face = raw["observations"][index]["detections"][0]
        endpoint.update(position=face["center_plot"], position_source="observed",
                        identity_status="assigned", method="v2_track_assignment",
                        observation_ids=[face["detection_id"]])
    for frame in frames[8:11]:
        frame["players"][0].update(
            position=origin["position"], method="v2_last_or_next_location",
            position_source="prior_only", identity_status="ambiguous",
        )
    frames[10]["players"][0].update(method="v2_bracket", position_source="interpolated")
    if clock_kind == "obscured_landing":
        frames[10]["players"][0].update(position_source="prior_only", method="v2_last_or_next_location")
    frames[9]["validity"] = {"clock_span_kind": "live" if clock_kind == "obscured_landing" else clock_kind}
    if clock_kind == "identity_conflict":
        frames[9]["validity"] = {"clock_span_kind": "live"}
        frames[9]["players"][0].update(
            identity_conflict=True, position=None, position_source=None,
        )
        landing["break_before"] = True
    before = deepcopy(routes)
    monkeypatch.setattr(omen, "_native_phases", lambda *args: (([0, 1, 1, None, 1], 0, 1) if clock_kind == "obscured_landing" else ([0, None, 1, 1, 1], 0, 2)))

    events = omen.resolve_omen_gaps(routes, raw, SOURCE)

    if clock_kind in {"pause", "missing", "replay", "identity_conflict"}:
        assert events == []
        assert routes == before
        return
    arrival = 8 if clock_kind == "obscured_landing" else 9
    occluded = 10 if clock_kind == "obscured_landing" else 8
    assert len(events) == 1 and events[0]["video_ms"] == frames[arrival]["video_ms"]
    assert frames[occluded]["players"][0]["position"] is None
    assert frames[occluded]["players"][0]["position_source"] is None
    assert frames[arrival]["players"][0]["position"] == landing["position"]
    assert frames[arrival]["players"][0]["verified_displacement"]["evidence_id"] == events[0]["evidence_id"]
    assert frames[11]["players"][0]["position"] == landing["position"]
    assert all(f["players"][1] == old["players"][1] for f, old in zip(frames, before["frames"]))


@pytest.mark.parametrize(
    "reason",
    ["spike", "rival", "crowd", "cut", "dead", "existing", "pixels", "replay", "weak"],
)
def test_unsupported_switch_preserves_exclusion(monkeypatch, reason):
    raw = switch_clip()
    existing = []
    if reason == "spike":
        raw["observations"] = raw["observations"][:10]
    if reason in ("rival", "crowd"):
        ob = raw["observations"][8 if reason == "crowd" else 10]
        d = deepcopy(ob["detections"][0])
        d.update(
            detection_id="other",
            center_px=[72, 20] if reason == "crowd" else [10, 20],
            visual_identity_scores={"b" if reason == "crowd" else "a": 1},
        )
        ob["detections"].append(d)
    if reason in ("cut", "replay"):
        raw["frames"][7]["validity"] = {
            "cut" if reason == "cut" else "broadcast_replay": True
        }
    if reason == "dead":
        raw["frames"][9]["players"][0]["life_state"] = "dead"
    if reason == "existing":
        existing = [dict(player_uid="a", video_ms=800)]
    if reason == "weak":
        for ob in raw["observations"][8:]:
            ob["detections"][0]["visual_identity_scores"] = {"a": 0.51, "b": 0.49}
    monkeypatch.setattr(
        movement,
        "_native_change",
        (lambda *a, **kw: None) if reason == "pixels" else pixels,
    )
    assert movement.portrait_relocations(raw, SOURCE, existing) == []
