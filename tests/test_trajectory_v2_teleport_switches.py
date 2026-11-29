from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_v2_relocations as movement
from src.vod_enrichment.trajectory_route_displacements import BIND_OVERVIEW, BIND_PORTALS
from test_trajectory_v2_visual_boundaries import SOURCE, pixels, switch_clip


def relocation_clip(agent, start, end):
    raw = switch_clip()
    raw["roster"][0]["agent"] = agent
    raw["observations"] = raw["observations"][6:10]
    for observation in raw["observations"]:
        xy = start if observation["video_ms"] < 750 else end
        observation["detections"][0].update(center_plot=xy, center_px=xy)
    return raw


@pytest.mark.parametrize("agent", ["omen", "chamber", "yoru", "Waylay", "phoenix", "jett"])
def test_short_switch_needs_teleport_eligibility_and_exclusive_native_evidence(
    monkeypatch, agent,
):
    raw = relocation_clip(agent, [10, 20], [17, 20])
    source = dict(SOURCE, avatar_diameter_px=6)
    monkeypatch.setattr(movement, "_native_change", pixels)
    events = movement.portrait_relocations(raw, source, [])
    assert [event["video_ms"] for event in events] == ([] if agent == "jett" else [750])


@pytest.mark.parametrize("reverse, registered, expected", [
    (False, True, True), (True, True, False), (False, False, False),
])
@pytest.mark.parametrize("gate", BIND_PORTALS)
def test_bind_gate_local_switch_requires_registered_directed_pair(
    monkeypatch, gate, reverse, registered, expected,
):
    name, entry, exit_xy = gate
    start, end = (exit_xy, entry) if reverse else (entry, exit_xy)
    raw = relocation_clip("jett", start, end)
    source = deepcopy(SOURCE)
    source["avatar_diameter_px"] = 5
    if registered:
        source["registration"]["overview_sha256"] = BIND_OVERVIEW
    monkeypatch.setattr(movement, "_native_change", pixels)
    events = movement.portrait_relocations(raw, source, [])
    assert [event["portal"] for event in events] == ([name] if expected else [])


def test_short_switch_within_running_speed_is_rejected(monkeypatch):
    raw = relocation_clip("chamber", [10, 20], [13.5, 20])
    source = dict(SOURCE, avatar_diameter_px=1)
    monkeypatch.setattr(movement, "_native_change", pixels)
    assert movement.portrait_relocations(raw, source, []) == []

@pytest.mark.parametrize(("agent", "expected"), [("waylay", False), ("chamber", True)])
def test_short_switch_uses_fast_movement_limit_for_waylay(monkeypatch, agent, expected):
    raw = relocation_clip(agent, [10, 20], [16, 20])
    source = dict(SOURCE, avatar_diameter_px=5)
    monkeypatch.setattr(movement, "_native_change", pixels)
    assert bool(movement.portrait_relocations(raw, source, [])) is expected


@pytest.mark.parametrize(("start_ms", "accepted"), [(750, False), (775, False), (800, True)])
def test_direct_gate_switch_checks_the_full_interval_of_an_existing_rival(
    monkeypatch, start_ms, accepted,
):
    name, entry, exit_xy = BIND_PORTALS[1]
    raw = relocation_clip("jett", entry, exit_xy)
    source = deepcopy(SOURCE)
    source["registration"]["overview_sha256"] = BIND_OVERVIEW
    other = dict(
        player_uid="b", portal=name, verified=True, evidence_id="strong",
        previous_video_ms=start_ms, video_ms=900,
    )
    monkeypatch.setattr(movement, "_native_change", pixels)
    assert bool(movement.portrait_relocations(raw, source, [other])) is accepted
    assert other["verified"]


def test_direct_gate_geometry_does_not_override_the_fast_movement_limit(monkeypatch):
    _, entry, exit_xy = BIND_PORTALS[1]
    length = sum((b - a) ** 2 for a, b in zip(entry, exit_xy)) ** .5
    start = [a + 3.5 * (b - a) / length for a, b in zip(entry, exit_xy)]
    end = [b - 5.8 * (b - a) / length for a, b in zip(entry, exit_xy)]
    raw = relocation_clip("jett", start, end)
    source = deepcopy(SOURCE)
    source["registration"]["overview_sha256"] = BIND_OVERVIEW
    source["avatar_diameter_px"] = 5
    monkeypatch.setattr(movement, "_native_change", pixels)
    assert movement.portrait_relocations(raw, source, []) == []


@pytest.mark.parametrize(("rival_start", "conflicts"), [(100, True), (130, True), (160, False)])
def test_portal_candidates_require_distinct_intervals(rival_start, conflicts):
    from src.vod_enrichment.trajectory_teleport import competing_portal_switches

    gate = BIND_PORTALS[1][0]
    first = dict(evidence_id="first", player_uid="a", portal=gate, previous_video_ms=70, video_ms=100)
    second = dict(evidence_id="second", player_uid="b", portal=gate, previous_video_ms=rival_start, video_ms=190)
    times = list(range(10, 191, 30))
    assert competing_portal_switches([first, second], [], times) == (
        {"first", "second"} if conflicts else set()
    )

@pytest.mark.parametrize(
    ("gap_player", "gap_start", "expected_direct", "expected_gap"),
    [("b", 100, [], set()), ("b", 130, [], set()),
     ("b", 160, ["direct"], {"gap"}), ("a", 100, ["direct"], set())],
)
def test_portal_switches_are_jointly_adjudicated_across_readers(
    gap_player, gap_start, expected_direct, expected_gap,
):
    from src.vod_enrichment.trajectory_teleport import select_portal_switches

    gate = BIND_PORTALS[1][0]
    direct = dict(evidence_id="direct", player_uid="a", portal=gate, previous_video_ms=70, video_ms=100)
    gap = dict(evidence_id="gap", player_uid=gap_player, portal=gate, previous_video_ms=gap_start, video_ms=190)
    accepted, gap_ids = select_portal_switches([direct], [gap], [], list(range(10, 191, 30)))
    assert [event["evidence_id"] for event in accepted] == expected_direct
    assert gap_ids == expected_gap


def test_existing_gate_reading_takes_priority_over_both_new_readers():
    from src.vod_enrichment.trajectory_teleport import select_portal_switches

    gate = BIND_PORTALS[1][0]
    strong = dict(evidence_id="strong", player_uid="strong", portal=gate, previous_video_ms=70, video_ms=100)
    direct = dict(evidence_id="direct", player_uid="direct", portal=gate, previous_video_ms=40, video_ms=70)
    gap = dict(evidence_id="gap", player_uid="gap", portal=gate, previous_video_ms=100, video_ms=190)
    existing = [strong]
    assert select_portal_switches([direct], [gap], existing, list(range(10, 191, 30))) == ([], set())
    assert existing == [strong]

@pytest.mark.parametrize("strong_result", ["preserved", "missing_event", "missing_path", "changed_path"])
def test_independent_direct_gate_cannot_erase_an_existing_native_exit(monkeypatch, strong_result):
    from src.vod_enrichment import trajectory_video_recovery as production

    gate = BIND_PORTALS[1][0]
    strong = dict(evidence_id="strong", player_uid="b", portal=gate, verified=True,
                  previous_video_ms=70, video_ms=100)
    direct = dict(evidence_id="direct", player_uid="a", portal=gate, verified=True,
                  previous_video_ms=160, video_ms=190)
    original = dict(frames=[
        dict(video_ms=t, players=[
            dict(player_uid="a"),
            dict(player_uid="b", **(
                dict(method="v2_native_portal_exit", position=[50, 50], observation_ids=["strong"])
                if t == 100 else {}
            )),
        ]) for t in (70, 100, 130, 160, 190)
    ])
    input_raw = {"visual_relocations": []}
    original_stats = ([strong], 0, 0, 0, 0)
    monkeypatch.setattr(production, "collect_teleport_gaps", lambda *a, **k: [])
    monkeypatch.setattr(production, "existing_portal_evidence", lambda r, w: w["visual_relocations"])

    def solve(tentative):
        assert tentative["visual_relocations"] == [direct]
        solved = deepcopy(original)
        solved["frames"][-1]["players"][0].update(
            break_before=True, verified_displacement={"evidence_id": "direct"}
        )
        return solved

    def finish(tentative, solved):
        assert tentative["visual_relocations"] == [direct]
        state = solved["frames"][1]["players"][1]
        if strong_result == "missing_path":
            state.pop("method")
        if strong_result == "changed_path":
            state["position"] = [51, 51]
        return ([] if strong_result == "missing_event" else [strong], 0, 0, 0, 0)

    result, stats, accepted, gap_ids = production._resolve_deferred_portals(
        input_raw, original, original_stats, [direct], {}, solve, finish,
    )
    assert input_raw["visual_relocations"] == []
    assert stats[0] == [strong]
    assert gap_ids == set()
    assert result["frames"][1]["players"][1]["position"] == [50, 50]
    if strong_result == "preserved":
        assert accepted == [direct]
        assert result["frames"][-1]["players"][0]["break_before"]
    else:
        assert accepted == []
        assert result is original


def test_native_switch_cannot_reuse_conflicted_pose_as_witness(monkeypatch):
    raw = relocation_clip("omen", [10, 20], [17, 20])
    source = dict(SOURCE, avatar_diameter_px=6)
    monkeypatch.setattr(movement, "_native_change", pixels)
    assert movement.portrait_relocations(raw, source, [])
    routes = {"frames": deepcopy(raw["frames"])}
    routes["frames"][9]["players"][0].update(identity_conflict=True, position=None)
    assert movement.portrait_relocations(raw, source, [], routes=routes) == []
