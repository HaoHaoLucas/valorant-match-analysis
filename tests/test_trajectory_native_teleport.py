"""Exercise the native portrait verifier with deterministic minimap pixels."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_v2_omen as native
from src.vod_enrichment.trajectory_route_displacements import BIND_OVERVIEW, BIND_PORTALS


def fixture(agent, portal=None, *, decoy=False, walking=False, corridor=False):
    origin, landing = ([20, 20], [42, 20]) if portal is None else portal[1:]
    source = {
        "registration": {"rect": [0, 0, 144, 144],
                         "homography": [[.8, 0, 0], [0, .8, 0], [0, 0, 1]],
                         "overview_sha256": BIND_OVERVIEW if portal else None},
        "avatar_diameter_px": 8,
        "media_path": "synthetic",
    }
    methods = ["measured", "v2_bracket", "v2_registered_edge_approach",
               "short_minimap_dropout", "v2_last_or_next_location", "measured"]
    frames, observations, pixels = [], [], {}
    rng = np.random.default_rng(247)
    background = rng.integers(0, 50, (144, 144, 3), dtype=np.uint8)
    icon = rng.integers(50, 250, (9, 9, 3), dtype=np.uint8)

    def draw(image, center):
        x, y = (round(v / .8) for v in center)
        image[y - 4:y + 5, x - 4:x + 5] = icon

    for i, method in enumerate(methods):
        t = i * 33
        p = dict(player_uid="player", life_state="alive", life_segment_id="life",
                 position=[31, 20], position_source="interpolated", observation_ids=[],
                 identity_status="assigned", method=method)
        detections = []
        if i in (0, 5):
            p.update(position=list(origin if i == 0 else landing), position_source="observed",
                     observation_ids=[str(i)])
            detections.append(dict(detection_id=str(i), center_plot=p["position"],
                                   visual_identity_scores={"player": 1}, visual_team_uid="team"))
        if i == 4:
            p.update(position=list(origin), position_source="prior_only")
        if walking and i == 2:
            detections.append(dict(detection_id="center", center_plot=[31, 20],
                                   visual_identity_scores={"player": 1}, visual_team_uid="team"))
        frames.append(dict(video_ms=t, round_uid="r", view_valid=True, players=[p]))
        observations.append(dict(video_ms=t, detections=detections))
        image = background.copy()
        if i < 2 or decoy and i == 3:
            draw(image, origin)
        if i > 2:
            draw(image, landing)
        if corridor and i == 2:
            draw(image, [31, 20])
        pixels[t] = image
    routes = dict(frames=frames, roster=[dict(player_uid="player", team_uid="team", agent=agent)])
    return routes, dict(asset_id="video", observations=observations), source, pixels


@pytest.mark.parametrize(
    ("agent", "portal"),
    [(agent, None) for agent in ("omen", "yoru", "chamber", "waylay", "phoenix")]
    + [("jett", portal) for portal in BIND_PORTALS],
)
def test_native_teleport_removes_all_inferred_crossing_positions(monkeypatch, agent, portal):
    routes, raw, source, pixels = fixture(agent, portal)
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))
    before = deepcopy(routes)
    events = native.resolve_teleport_gaps(routes, raw, source)
    assert len(events) == 1
    event, = events
    assert event["video_ms"] == 99
    assert event["previous_video_ms"] == 33
    assert event.get("portal") == (portal[0] if portal else None)
    states = [f["players"][0] for f in routes["frames"]]
    old = [f["players"][0] for f in before["frames"]]
    assert states[0] == old[0]
    assert states[-1]["observation_ids"] == old[-1]["observation_ids"]
    assert states[-1]["position"] == old[-1]["position"]
    assert states[1]["position"] == states[0]["position"]
    assert states[2]["position"] is None
    assert states[3]["position"] == states[4]["position"] == states[-1]["position"]
    assert states[3]["break_before"]
    assert states[3]["verified_displacement"]["kind"] == event["kind"]


@pytest.mark.parametrize("reason", ["decoy", "moving", "corridor", "cut", "wrong_agent", "competition"])
def test_native_switch_requires_live_exclusive_teleport_evidence(monkeypatch, reason):
    routes, raw, source, pixels = fixture("jett" if reason == "wrong_agent" else "yoru",
                                         decoy=reason == "decoy", walking=reason == "moving",
                                         corridor=reason == "corridor")
    if reason == "cut":
        routes["frames"][2]["validity"] = {"cut": True}
    if reason == "competition":
        competing = deepcopy(raw["observations"][0]["detections"][0])
        competing["detection_id"] = "other"
        raw["observations"][0]["detections"].append(competing)
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))
    before = deepcopy(routes)
    assert native.resolve_teleport_gaps(routes, raw, source) == []
    assert routes == before

@pytest.mark.parametrize(
    ("agent", "portal", "cadence", "corridor", "possible"),
    [("yoru", None, 20, False, True), ("waylay", None, 20, False, True),
     ("waylay", None, 42, False, False), ("waylay", None, 20, True, False),
     ("jett", BIND_PORTALS[1], 20, False, True), ("jett", BIND_PORTALS[1], 30, False, False)],
)
def test_long_unknown_interval_never_certifies_a_teleport(monkeypatch, agent, portal, cadence, corridor, possible):
    routes, raw, source, pixels = fixture(agent, portal, corridor=corridor)
    original = routes["frames"]
    frames = []
    extended = {}
    for base in original:
        copies = 12 if base is original[2] else 6
        for _ in range(copies):
            frame = deepcopy(base)
            t = len(frames) * cadence
            frame["video_ms"] = t
            frame["players"][0].update(position_source="interpolated", observation_ids=[])
            frames.append(frame)
            extended[t] = pixels[base["video_ms"]]
    frames[0]["players"] = original[0]["players"]
    frames[-1]["players"] = original[-1]["players"]
    raw["observations"][-1]["video_ms"] = frames[-1]["video_ms"]
    raw["observations"] = [raw["observations"][0], raw["observations"][-1]]
    routes["frames"] = frames
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, extended[t]) for t in times))
    before = deepcopy(routes)
    events = native.resolve_teleport_gaps(routes, raw, source)
    if not possible:
        assert not events
        assert routes == before
        return
    event, = events
    assert not event["verified"]
    assert event["kind"] == "possible_visual_relocation"
    assert event.get("portal") == (portal[0] if portal else None)
    assert all(f["players"][0]["position"] is None for f in frames[12:24])
    landing = frames[24]["players"][0]
    assert landing["boundary_reason"] == "native_teleport_timing_unconfirmed"
    assert "verified_displacement" not in landing


def test_first_observed_landing_can_use_next_frame_for_persistence(monkeypatch):
    routes, raw, source, pixels = fixture("chamber")
    frames = routes["frames"]
    previous = deepcopy(frames[-1])
    previous["video_ms"] += 33
    pixels[previous["video_ms"]] = pixels[frames[-1]["video_ms"]]
    for frame in frames[3:5]:
        pixels[frame["video_ms"]] = pixels[frames[2]["video_ms"]]
    pixels[frames[2]["video_ms"]] = pixels[frames[1]["video_ms"]]
    frames.append(previous)
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))
    event, = native.resolve_teleport_gaps(routes, raw, source)
    assert event["video_ms"] == frames[-2]["video_ms"]
    assert frames[-2]["players"][0]["position_source"] == "observed"
    assert frames[-2]["players"][0]["observation_ids"] == ["5"]
    assert frames[-2]["players"][0]["break_before"]

def test_omen_landing_survives_another_named_omen_and_later_layout_dropout(monkeypatch):
    routes, raw, source, pixels = fixture("omen", corridor=True)
    frames = routes["frames"]
    raw["observations"][2]["detections"].append(
        dict(center_plot=[31, 20], visual_team_uid="opposing",
             visual_identity_scores={"opponent": .98, "player": .02})
    )
    raw["observations"][3]["detections"].append(
        dict(center_plot=[42, 20], visual_team_uid=None,
             visual_identity_scores={"player": .85})
    )
    dropout = deepcopy(frames[-2])
    dropout.update(video_ms=145, view_valid=False,
                   validity={"cut": False, "layout_valid": False, "registration_valid": False})
    dropout["players"][0].update(position=None, position_source=None)
    frames.insert(-1, dropout)
    pixels[145] = pixels[132]
    old_dropout = deepcopy(dropout)
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))

    event, = native.resolve_teleport_gaps(routes, raw, source)
    assert event["verified"] and event["video_ms"] == 99
    assert frames[4]["players"][0]["position"] == [42, 20]
    assert dropout == old_dropout
    assert frames[-1]["players"][0]["break_before"]


@pytest.mark.parametrize("rival_center", [[18.5, 20], [42, 20]])
def test_interior_duplicate_proposals_are_grouped_only_at_one_anchor(monkeypatch, rival_center):
    routes, raw, source, pixels = fixture("yoru")
    raw["observations"][1]["detections"] = [
        dict(center_plot=[20, 20], visual_team_uid="team", visual_identity_scores={"player": .98}),
        dict(center_plot=rival_center, visual_team_uid="team", visual_identity_scores={"player": .88}),
    ]
    before = deepcopy(routes)
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))

    events = native.resolve_teleport_gaps(routes, raw, source)
    if rival_center == [42, 20]:
        assert not events
        assert routes == before
    else:
        event, = events
        assert event["video_ms"] == 99
        assert routes["frames"][2]["players"][0]["position"] is None

@pytest.mark.parametrize(("other_start", "accepted"), [(99, False), (132, False), (165, True)])
def test_gap_gate_switch_respects_an_existing_rival_on_nearby_native_frames(
    monkeypatch, other_start, accepted,
):
    portal = BIND_PORTALS[1]
    routes, raw, source, pixels = fixture("jett", portal)
    raw["visual_relocations"] = [dict(
        evidence_id="strong", player_uid="other", portal=portal[0], verified=True,
        previous_video_ms=other_start, video_ms=165,
    )]
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))
    before = deepcopy(routes)
    assert bool(native.resolve_teleport_gaps(routes, raw, source)) is accepted
    if not accepted:
        assert routes == before

def test_a_rejected_gate_gap_does_not_reappear_on_a_second_solve(monkeypatch):
    routes, raw, source, pixels = fixture("jett", BIND_PORTALS[1])
    monkeypatch.setattr(native, "_crops_at", lambda path, rect, times: ((t, pixels[t]) for t in times))
    assert native.collect_teleport_gaps(routes, raw, source, portals_only=True)
    before = deepcopy(routes)
    assert native.resolve_teleport_gaps(routes, raw, source, allowed_portal_ids=set()) == []
    assert routes == before
