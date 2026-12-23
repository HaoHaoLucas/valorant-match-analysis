"""Test wall checks separately from detector-based identity decisions."""

from copy import deepcopy
from math import dist
import numpy as np
import pytest
from src.vod_enrichment.trajectory_route_surface import Surface
from .test_mirror_path_evidence import data as data
from .test_mirrored_brackets import example as example
from .mirrored_brackets import proposals
from . import physical_paths as physics


@pytest.fixture
def world(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(physics, "load", lambda *_: surface)
    return surface


def test_wall_and_corner_crossing_even_with_clear_ends(world):
    world.walk[100, 32] = False
    assert not physics._clear(world, [15.7, 50], [16.3, 50])
    assert not physics._clear(world, [15.5, 50], [16, 50.5])
    assert physics._clear(world, [15.5, 50.5], [16, 50.5])
    assert not physics._clear(world, [15, 50], [17, 50])


def test_separate_local_repairs_hold_anchors_and_interior_still(world):
    times = list(range(0, 1100, 100))
    clean = [[15, 50] for t in times]
    bad = deepcopy(clean)
    bad[2] = [15, 50.5]
    bad[7] = [15, 51]
    world.walk[101, 30] = False
    fixed, count = physics._repair(world, times, bad)
    assert fixed == clean
    assert count == 4
    assert not physics._bad(world, times, fixed)


def test_registered_detour_and_unreachable_wall(world):
    world.distance[100, 32] = 1.0
    world.walk[100, 32] = False
    times = list(range(0, 1050, 50))
    xy = [[14 + i * 0.2, 50] for i in range(len(times))]
    path, n = physics._repair(world, times, xy)
    assert n > 0 and path[0] == xy[0] and path[-1] == xy[-1]
    assert not physics._bad(world, times, path)
    assert max(dist(p, q) for p, q in zip(path, xy)) <= 2
    world.walk[:, 32] = False
    assert physics._repair(world, times, xy) is None


def test_accepts_or_corrects_without_changing_input(example, world):
    route, source = example
    plans = proposals(route, source)
    (a,) = physics.physical_proposals(route, source, plans)
    assert a["points"] == plans[0]["points"]
    assert a["physical_evidence"]["changed_points"] == 0
    plans[0]["points"][25]["position"] = [16, 51]
    backup = deepcopy(plans)
    (b,) = physics.physical_proposals(route, source, plans)
    assert plans == backup
    assert b["physical_evidence"]["changed_points"] == 1
    assert b["physical_evidence"]["invalid_edges_before"] == 2
    assert b["physical_evidence"]["invalid_edges_after"] == 0


@pytest.mark.parametrize(
    "reason",
    [
        "bind",
        "teleport",
        "ability",
        "death",
        "cut",
        "grid",
        "mask",
        "bad_anchor",
        "no_anchor",
        "unbounded",
    ],
)
def test_untrusted_paths_abstain(example, world, monkeypatch, reason):
    route, source = example
    plans = proposals(route, source)
    fs = route["frames"]
    if reason == "bind":
        source.update(map_name="bind")
    if reason == "teleport":
        route["roster"][0].update(agent="omen")
    if reason == "ability":
        fs[3]["players"][0]["verified_displacement"] = {"kind": "ability_displacement"}
    if reason == "death":
        fs[3]["players"][0]["life_state"] = "dead"
    if reason == "cut":
        fs[2]["cut"] = True
    if reason == "grid":
        plans[0]["points"].pop()
    if reason == "mask":
        monkeypatch.setattr(physics, "load", lambda *_: None)
    if reason == "bad_anchor":
        world.walk[100, 30] = False
    if reason == "no_anchor":
        fs[-1]["players"][0]["observation_ids"] = []
    if reason == "unbounded":
        plans[0]["points"][12]["position"] = [20, 50]
    assert physics.physical_proposals(route, source, plans) == []


def test_movement_exception_on_guide_also_blocks_identity(data):
    from .mirror_path_evidence import evaluate

    data[1]["frames"][16]["players"][2]["verified_displacement"] = {
        "kind": "ability_displacement"
    }
    assert not evaluate(*data)
