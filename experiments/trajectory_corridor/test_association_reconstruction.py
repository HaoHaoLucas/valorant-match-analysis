from copy import deepcopy

import pytest

from .association_reconstruction import reconstruct
from .perception_association import Association
from .test_perception_association import scene


def test_estimates_preserve_measurements_and_link_to_original_sources():
    grid = Association(scene())
    measured = grid.solve("visual")["measured"]
    del measured["a"][4]
    frozen = deepcopy(measured)
    estimates = reconstruct(grid, measured)
    assert measured == frozen
    assert not estimates["b"]
    assert set(estimates["a"]) == {1, 3, 4}
    mid = estimates["a"][1]
    assert mid["position_source"] == "interpolated"
    assert mid["source_indices"] == [0, 2]
    assert mid["position"] == pytest.approx([20 + .2 * 33 / 67, 30])
    tail = estimates["a"][4]
    assert tail["position_source"] == "prior_only"
    assert tail["source_indices"] == [2]
    assert "detection_id" not in tail
    tail["position"][0] = -1
    assert measured == frozen


def test_long_gap_present_only_under_explicit_prior_comparison():
    grid = Association(scene())
    measured = grid.solve("visual")["measured"]
    del measured["a"][2]
    # Adjacent native frames remain valid while support is sparse.
    raw = scene()
    for x in raw["frames"] + raw["observations"]:
        x["video_ms"] *= 4
    measured["a"][4]["video_ms"] *= 4
    alt = Association(raw)
    assert reconstruct(alt, measured)["a"][1]["source_indices"] == [0, 4]


@pytest.mark.parametrize("key,value", [
    ("video_ms", -1), ("detection_id", "absent"), ("detection_id", []),
    ("detection_id", "2"), ("position", [20, 31]),
])
def test_invalid_native_support_is_never_reused(key, value):
    grid = Association(scene())
    measured = grid.solve("visual")["measured"]
    measured["a"][0][key] = value
    with pytest.raises(ValueError, match="native measurement"):
        reconstruct(grid, measured)


def test_single_owner_and_no_links_across_life_or_video_gaps():
    grid = Association(scene())
    measured = grid.solve("visual")["measured"]
    with pytest.raises(ValueError):
        reconstruct(grid, dict(measured, b=measured["a"]))
    with pytest.raises(ValueError):
        reconstruct(grid, {"unknown": {}})
    with pytest.raises(ValueError):
        reconstruct(grid, {"a": {True: measured["a"][0]}})
    with pytest.raises(ValueError):
        reconstruct(grid, {"a": []})
    for boundary in ("invalid", "dead", "new_life"):
        raw = scene()
        if boundary == "invalid":
            raw["frames"][1]["view_valid"] = False
        elif boundary == "dead":
            raw["frames"][1]["players"][0]["life_state"] = "dead"
        else:
            for f in raw["frames"][1:]:
                f["players"][0]["life_segment_id"] = 2
        alt = Association(raw)
        assert not reconstruct(alt, {"a": {0: measured["a"][0]}})["a"]
