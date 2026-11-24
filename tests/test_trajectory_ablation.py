from copy import deepcopy
import json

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
    "field,value",
    [("view_valid", False), ("frame_id", 17), ("video_ms", 1), ("action_ms", 1000)],
)
def test_compare_rejects_frame_changes(field, value):
    before = bundle()
    after = deepcopy(before)
    after["frames"][0][field] = value
    with pytest.raises(ValueError, match="frame"):
        compare(before, after, [])


def test_off_grid_and_duplicate_references_fail():
    b = bundle()
    ref = dict(
        round_uid="r", video_ms=101, player_uid="a", position=[1, 1], kind="review"
    )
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


def test_independent_reference_sources_can_share_a_native_cell():
    b = bundle()
    ref = dict(
        round_uid="r", video_ms=0, player_uid="a", position=[1, 1], kind="manual"
    )
    result = compare(b, b, [ref, dict(ref, kind="rib")])
    assert set(result["reference_metrics"]) == {"manual", "rib"}
    assert len(result["cells"]) == 2


def test_measurement_loss_survives_replacement_by_camera_estimate():
    before = bundle()
    after = deepcopy(before)
    before["frames"][0]["players"][0].update(position=[1, 2], position_source="tracked")
    after["frames"][0]["players"][0]["camera_gap_estimate"] = dict(
        position=[1, 2], position_source="prior_only"
    )
    counts = compare(before, after, [])["counts"]
    assert counts["lost_measurements"] == 1
    assert counts["lost"] == 0
    assert counts["coordinates_changed"] == 0


def test_missing_duration_resets_at_a_new_life_segment():
    b = bundle()
    for frame, segment in zip(b["frames"], ["first", "first", "revived"]):
        frame["players"][0]["life_segment_id"] = segment
    assert compare(b, b, [])["longest_missing_ms"] == [100, 100]


def test_cli_rejects_unplanned_reconstruction_changes(tmp_path):
    from src.vod_enrichment import trajectory_ablation_metrics as evaluator
    from src.vod_enrichment.trajectory_reconstruction import sha

    argv = []
    for name in ("before", "after"):
        folder = tmp_path / name
        folder.mkdir()
        routes = folder / "routes.json"
        routes.write_text(json.dumps(bundle()))
        (folder / "receipt.json").write_text(
            json.dumps(
                dict(
                    routes_sha256=sha(routes),
                    inputs=dict(
                        config_sha256="same",
                        media_sha256="same",
                        search_sha256="same",
                        reconstruction_sha256=name,
                    ),
                )
            )
        )
        argv.extend(["--" + name, str(folder)])
    refs = tmp_path / "refs.json"
    refs.write_text("[]")
    out = tmp_path / "report.json"
    argv.extend(["--references", str(refs), "--output", str(out)])
    with pytest.raises(ValueError, match="reconstruction_sha256"):
        evaluator.main(argv)
    assert not out.exists()
    evaluator.main([*argv, "--allow-reconstruction-change"])
    assert json.loads(out.read_text())["reconstruction_sha256"] == ["before", "after"]


def test_screen_reports_unavailable_native_seeds_when_proposals_omitted(
    tmp_path, monkeypatch
):
    from src.vod_enrichment import trajectory_ablation_screen as screen
    from src.vod_enrichment.trajectory_reconstruction import sha

    def put(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return dict(path=str(path), sha256=sha(path))

    case = dict(
        round_uid="r",
        raw=put("raw.json", bundle()),
        config=put("config.json", {"sources": {"map": {}}}),
        references=put("refs.json", []),
    )
    provenance = {
        field: put(name, [])["sha256"]
        for field, name in (
            ("appearance_sha256", "appearance.json"),
            ("team_centers_sha256", "team-centers.json"),
            ("movements_sha256", "movement-events.json"),
            ("flow_sha256", "native-flow.json"),
        )
    }
    provenance["supplementary"] = {}
    case["receipt"] = put(
        "receipt.json",
        dict(
            round_uid="r",
            inputs=dict(
                reconstruction_sha256=case["raw"]["sha256"],
                config_sha256=case["config"]["sha256"],
            ),
            provenance=provenance,
        ),
    )
    frozen = put("case.json", case)
    monkeypatch.setattr(screen.surface, "load", lambda *args: None)
    monkeypatch.setattr(screen, "replay", lambda bundle, *args: bundle)
    monkeypatch.setattr(screen, "measure", lambda routes: {})
    out = tmp_path / "out"
    screen.main(
        ["--case", frozen["path"], "--output", str(out), "--arms", "no_native_seeds"]
    )
    assert json.loads((out / "baseline.json").read_text())["native_seed_count"] is None
    assert (
        json.loads((out / "no_native_seeds.json").read_text())["status"]
        == "unavailable"
    )
    failure = tmp_path / "interrupted"

    def fail_on_repeat(bundle, *args):
        if args[-1] == "repeat":
            raise RuntimeError("interrupted second arm")
        return bundle

    monkeypatch.setattr(screen, "replay", fail_on_repeat)
    with pytest.raises(RuntimeError, match="second arm"):
        screen.main(
            ["--case", frozen["path"], "--output", str(failure), "--arms", "repeat"]
        )
    assert not failure.exists()


def test_overlay_ablation_keeps_the_original_cut_in_the_fixed_grid():
    before = bundle()
    cut = before["frames"][1]
    cut.update(
        view_valid=False,
        validity={"cut": True, "layout_valid": True, "registration_valid": True},
    )
    after = deepcopy(before)
    frame = after["frames"][1]
    frame["view_valid"] = True
    frame["overlay_continuity_index"] = 0
    frame["validity"].update(cut=False, source_picture_cut=True)
    counts = compare(before, after, [])["counts"]
    assert counts["display_validity_changed"] == 1
    assert counts["player_frames"] == 3
    frame["validity"]["registration_valid"] = False
    with pytest.raises(ValueError, match="validity"):
        compare(before, after, [])


def test_run_publishes_only_when_export_and_ablation_receipts_complete(
    tmp_path, monkeypatch
):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(dict(config="config.json", reconstruction="raw.json")))
    output = tmp_path / "export"

    def export(raw, config, destination, *, pipeline):
        assert pipeline == "legacy"
        destination.mkdir()
        (destination / "receipt.json").write_text("{}")
        return {}

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(harness.export, "run", export)
    with monkeypatch.context() as patch:
        patch.setattr(harness, "atomic_json", fail)
        with pytest.raises(OSError, match="disk full"):
            harness.run(case, output)
    assert not output.exists()
    harness.run(case, output)
    assert (output / "receipt.json").is_file() and (output / "ablation.json").is_file()
