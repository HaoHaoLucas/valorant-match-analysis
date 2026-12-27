import numpy as np
import pytest

from experiments.trajectory_corridor.perception_hud_stats import standard_death_evidence


def test_standard_death_requires_three_fields_and_no_hp():
    card = np.zeros((90, 320, 3), np.uint8)
    for x in (71, 91, 111):
        card[60:72, x : x + 8] = 210
    evidence = dict(named=True, active=False)
    assert standard_death_evidence(card, "left", **evidence)["life"] == "unknown"
    for x in (81, 101):
        card[58:74, x : x + 7] = 210
    assert standard_death_evidence(card, "left", **evidence)["life"] == "dead"
    assert standard_death_evidence(card[:, ::-1], "right", **evidence)["life"] == "dead"
    card[10:20, 276:280] = 240
    assert standard_death_evidence(card, "left", **evidence)["life"] == "unknown"
    evidence.update(active=True)
    assert standard_death_evidence(card, "left", **evidence)["life"] == "alive"
    evidence.update(named=False)
    assert standard_death_evidence(card, "left", **evidence)["life"] == "unknown"
    with pytest.raises(ValueError):
        standard_death_evidence(card[:, :310], "left", **evidence)
