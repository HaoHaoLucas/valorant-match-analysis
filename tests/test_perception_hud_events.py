"""Test direct screen evidence and causal transitions independently of replay events."""

import numpy as np
import pytest

from experiments.trajectory_corridor.perception_hud_events import (
    compact_evidence,
    eye_template,
    life_changes,
    spectator,
)


@pytest.fixture
def card():
    image = np.zeros((1080, 1920, 3), np.uint8)
    # Independent reference patch, arbitrary nonconstant binary pattern.
    image[579:591, 303:314] = 255
    return image, eye_template(image, 0)


def test_short_bar_requires_a_name_digits_and_score_glyphs(card):
    image, eye = card
    args = dict(positive_bar=False, named=True, eye=eye)
    image[616:622, 152:159] = [0, 0, 241]
    assert compact_evidence(image, 0, **args)["life"] == "unknown"
    image[611:618, 120:128] = 255
    image[591:600, 251:264] = 255
    item = compact_evidence(image, 0, **args)
    assert item["reason"] == "anchored_bar"
    assert item["life"] == "alive"
    assert item["observer_score"] > 0.99
    assert compact_evidence(image[:, ::-1], 5, **args)["life"] == "alive"
    args["named"] = False
    assert compact_evidence(image, 0, **args)["life"] == "unknown"


def test_missing_bar_or_grey_alone_is_not_death(card):
    image, eye = card
    args = dict(positive_bar=False, named=True, eye=eye)
    assert compact_evidence(image, 0, **args)["life"] == "unknown"
    image[614:625, 101:116] = 255
    assert compact_evidence(image, 0, **args)["life"] == "unknown"
    image[643:650, 103:114] = 255
    assert compact_evidence(image, 0, **args)["life"] == "dead"
    args["positive_bar"] = True
    assert compact_evidence(image, 0, **args)["life"] == "unknown"
    with pytest.raises(ValueError):
        compact_evidence(image[:720], 0, **args)
    with pytest.raises(ValueError):
        eye_template(np.zeros_like(image), 0)


def test_observer_requires_unique_margin_and_rejects_dead_slots():
    slots = [dict(observer_score=None, life="unknown") for _ in range(10)]
    assert spectator(slots) is None
    slots[7].update(observer_score=0.88, life="alive")
    assert spectator(slots) == 7
    slots[8].update(observer_score=0.80, life="alive")
    assert spectator(slots) is None
    slots[8].update(observer_score=0.5)
    slots[7].update(life="dead")
    assert spectator(slots) is None
    with pytest.raises(ValueError):
        spectator(slots[1:])


def test_distinguish_transition_evidence_from_causal_confirmation():
    samples = [
        "alive",
        "alive",
        "dead",
        "unknown",
        "dead",
        "dead",
        "dead",
        "alive",
        "alive",
        "alive",
        "unknown",
        "alive",
        "invalid",
        "dead",
        "dead",
    ]
    events = life_changes([(i * 200, life) for i, life in enumerate(samples)])
    assert events == [
        dict(kind="death", last_positive_ms=200, onset_ms=800, confirmed_ms=1000),
        dict(kind="return", last_positive_ms=1200, onset_ms=1400, confirmed_ms=1600),
    ]


def test_no_bridge_between_scoring_runs_or_after_a_long_abstention():
    values = [(0, "alive"), (200, "alive"), (600, "dead"), (800, "dead")]
    assert not life_changes(values)
    unknown = [(i * 200, "unknown") for i in range(2, 20)]
    assert not life_changes(values[:2] + unknown + [(4000, "dead"), (4200, "dead")])
    for invalid in [[(0, "missing")], [(100, "alive"), (100, "dead")]]:
        with pytest.raises(ValueError):
            life_changes(invalid)
