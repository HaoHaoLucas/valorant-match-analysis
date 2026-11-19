from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_ablation as harness
from src.vod_enrichment.trajectory_ablation_metrics import compare


def bundle():
    state = dict(
        player_uid="a", position=None, life_state="alive", identity_status="ambiguous"
    )
    return dict(
        asset_id="clip",
        map_uid="map",
        mode="video_only",
        coordinate_space="plot_percent",
        roster=[{"player_uid": "a"}],
        frames=[
            dict(
                round_uid="r",
                video_ms=t,
                frame_id=i,
                view_valid=True,
                players=[deepcopy(state)],
            )
            for i, t in enumerate([0, 100, 200])
        ],
    )


def test_compare_scores_fixed_grid_and_preserves_camera_source():
    before = bundle()
    after = deepcopy(before)
    after["frames"][1]["players"][0]["camera_gap_estimate"] = dict(
        position=[3, 4], position_source="prior_only", identity_status="ambiguous"
    )
    refs = [
        dict(round_uid="r", video_ms=t, player_uid="a", position=[0, 0], kind="review")
        for t in (0, 100)
    ]
    result = compare(before, after, refs)
    assert result["counts"]["gained"] == 1
    assert result["counts"]["all_after"] == 1
    assert result["longest_missing_ms"] == [200, 0]
    assert result["cells"][1]["after_source"] == "prior_only"
    assert result["reference_metrics"]["review"]["after"]["mean"] == 5
    assert result["reference_metrics"]["review"]["after"]["total"] == 2


@pytest.mark.parametrize(
    "field,value", [("view_valid", False), ("frame_id", 17), ("video_ms", 1)]
)
def test_compare_rejects_frame_changes(field, value):
    before = bundle()
    after = deepcopy(before)
    after["frames"][0][field] = value
    with pytest.raises(ValueError, match="frame"):
        compare(before, after, [])


def test_off_grid_and_duplicate_references_fail():
    b = bundle()
    ref = dict(round_uid="r", video_ms=101, player_uid="a")
    with pytest.raises(ValueError, match="outside"):
        compare(b, b, [ref])
    with pytest.raises(ValueError, match="Duplicate"):
        compare(b, b, [ref, ref])


def test_solver_interventions_restore_on_exception(monkeypatch):
    def inputs(bundle, appearance, **kwargs):
        return appearance, kwargs

    monkeypatch.setattr(harness.export.trajectory_routes, "recover", inputs)
    with pytest.raises(RuntimeError):
        with harness.intervention(["residual", "native_seeds", "gallery_matches"]):
            actual = harness.export.trajectory_routes.recover(
                {},
                {"frames": [1], "other": 2},
                centers=[1],
                native_centers=[2],
                flow=[3],
            )
            assert actual == ({"frames": [], "other": 2}, {"flow": [3]})
            raise RuntimeError()
    assert harness.export.trajectory_routes.recover is inputs
