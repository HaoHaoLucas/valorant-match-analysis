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
