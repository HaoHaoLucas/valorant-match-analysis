"""Map-grounded formation labels and the frontend region contract."""

from copy import deepcopy
import math

import pytest

from lightgbm.map_geometry import MAPS, geometry_for
from team_analysis.minimap import rib_to_plot
from team_analysis.occupancy import (
    UNKNOWN,
    geometry_payload,
    occupancy_for,
    occupancy_signature,
)


@pytest.mark.parametrize("map_name", sorted(MAPS))
def test_each_site_center_assigns_to_its_own_direction(map_name):
    occ = occupancy_for(map_name)
    for letter, xy in occ.sites:
        assert occ.assign(*xy) == f"{letter}侧"
        assert occ.assign_plot(*rib_to_plot(*xy, occ.bounds, map_name)) == f"{letter}侧"


@pytest.mark.parametrize(
    ("map_name", "left_to_right"),
    [
        ("bind", ["B", "A"]),
        ("breeze", ["B", "A"]),
        ("lotus", ["C", "B", "A"]),
        ("haven", ["C", "B", "A"]),
        ("fracture", ["A", "B"]),
        ("summit", ["A", "B"]),
    ],
)
def test_site_letters_are_map_specific(map_name, left_to_right):
    occ = occupancy_for(map_name)
    plotted = sorted((rib_to_plot(*xy, occ.bounds, map_name)[0], letter) for letter, xy in occ.sites)
    assert [letter for _, letter in plotted] == left_to_right


def test_three_a_two_b_labels_the_sides_not_bombsite_entry():
    occ = occupancy_for("bind")
    # Identical lateral positions at different depths stay in the same side;
    # they must not become bare A/B, or make a claim about spawn membership.
    positions = [(80, 25), (80, 50), (80, 80), (20, 30), (20, 80)]
    assert occupancy_signature(occ.assign_plot(*xy) for xy in positions) == "3A侧 2B侧"


@pytest.mark.parametrize("map_name", sorted(MAPS))
def test_payload_partitions_minimap_without_gaps_and_matches_classifier(map_name):
    occ = occupancy_for(map_name)
    payload = geometry_payload(map_name)
    regions = payload["occupancy_regions"]
    assert payload["occupancy_method"] == "site-projection-v1"
    assert "grid" not in payload
    assert regions[0]["min_x"] == 0
    assert regions[-1]["max_x"] == 100
    for idx, region in enumerate(regions):
        midpoint = (region["min_x"] + region["max_x"]) / 2
        assert occ.assign_plot(midpoint, 50) == region["label"]
        if idx:
            assert regions[idx - 1]["max_x"] == region["min_x"]
            assert occ.assign_plot(region["min_x"], 50) == region["label"]
    assert occ.assign_plot(100, 50) == regions[-1]["label"]


def test_unknown_map_and_invalid_coords_do_not_invent_a_site():
    assert occupancy_for("new-map").assign(0, 0) == UNKNOWN
    occ = occupancy_for("sunset")
    for bad in (math.nan, math.inf, -math.inf):
        assert occ.assign(bad, 0) == UNKNOWN
        assert occ.assign(0, bad) == UNKNOWN
        assert occ.assign_plot(bad, 50) == UNKNOWN
        assert occ.zone_index(bad, 0) == -1


def test_coach_facing_letter_correction_does_not_modify_model_geometry():
    before = deepcopy(MAPS)
    original_lotus = geometry_for("lotus")
    payload = geometry_payload("lotus")
    assert MAPS == before
    assert geometry_for("lotus") == original_lotus
    assert payload["sites"] == [list(xy) for xy in original_lotus.sites]
    assert {site["letter"] for site in payload["site_letters"]} == {"A", "B", "C"}
