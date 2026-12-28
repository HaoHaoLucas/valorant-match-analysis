import gzip
import json

import numpy as np
import pytest

from src.vod_enrichment import trajectory_video_recovery as video
from src.vod_enrichment.trajectory_evidence_replay import replay
from src.vod_enrichment.trajectory_pipeline import encode
from src.vod_enrichment.trajectory_explain import explain, _before_nms
from src.vod_enrichment.trajectory_reconstruction import read, sha


def _round(tmp_path, monkeypatch, *, overview=None, **options):
    media, config, models = [tmp_path / key for key in ("stream", "config", "models")]
    media.write_bytes(b"broadcast")
    registration = dict(rect=[0, 0, 200, 200], homography=[[.5, 0, 0], [0, .5, 0], [0, 0, 1]])
    if overview is not None:
        registration["overview_sha256"] = sha(overview)
    config.write_bytes(encode({"sources": {"m": dict(map_id="m", registration=registration, avatar_diameter_px=15)}}))
    models.write_bytes(b"{}")
    rid = "m-r001"

    def timeline(*args):
        return dict(map_uid="m", asset_id="video", coordinate_space="plot_percent",
                    roster=[dict(player_uid="p", team_uid="A", agent="omen", name="O")],
                    frames=[dict(round_uid=rid, video_ms=t, view_valid=True, validity={},
                                 players=[dict(player_uid="p", identity_status="unassigned", life_state="alive")])
                            for t in (0, 100, 200)], hud_mapping={"round_uid": rid},
                    spike_carrier_samples={}, provenance={"media_sha256": sha(media)})

    calls = []

    def detections(raw):
        raw["observations"] = [
            dict(video_ms=t, view_valid=True,
                 detections=[dict(detection_id=str(t), center_plot=[40, 40], center_px=[80, 80],
                                  identity_scores={"p": 1.0}, visual_team_uid="A")]) for t in (0, 100, 200)]
        return raw

    def detect(path, config, mapping, models, stage, **kwargs):
        calls.append("file")
        stage.mkdir()
        (stage / "raw.json").write_bytes(encode(detections(read(path))))

    def detect_bundle(bundle, source, mapping, models, **kwargs):
        calls.append("memory")
        return detections(json.loads(encode(bundle)))

    monkeypatch.setattr(video, "timeline", timeline)
    monkeypatch.setattr(video, "detect", detect)
    monkeypatch.setattr(video, "detect_bundle", detect_bundle)
    for capture, name in [(False, "original"), (True, "captured")]:
        video.run(media, config, "m", 1, models, tmp_path / name, deaths=False, movements=False,
                  team_groups=False, team_color_chain=False, lookback=False, capture_evidence=capture, **options)
    assert calls == ["memory", "file"]
    return tmp_path / "captured"


def test_freeze_reproduces_default_without_detection(tmp_path, monkeypatch):
    run = _round(tmp_path, monkeypatch)
    for name in ("detect", "detect_bundle"):
        monkeypatch.setattr(video, name, lambda *a, **kw: pytest.fail("unexpected inference"))
    new = tmp_path / "replay"
    assert replay(run, new)["identical"]
    for name in ("raw.json", "routes.json"):
        assert (run / name).read_bytes() == (new / name).read_bytes() == (tmp_path / "original" / name).read_bytes()
    assert not (tmp_path / "original" / "evidence").exists()
    assert "visual_relocations" not in json.loads(gzip.decompress((run / "evidence/initial.json.gz").read_bytes()))
    with gzip.open(new / "decisions.jsonl.gz") as f:
        rows = [json.loads(row) for row in f]
    assert rows[0]["kind"] == "input"
    assert any(row.get("owner") == "p" for row in rows)
    assert any(row.get("stage") == "expiry" for row in rows)
    assert rows[-1]["kind"] == "continuity"
    trace = explain(new, "p", 100., capture=run)
    assert [d["detection_id"] for d in trace["detections"]] == ["0", "100", "200"]
    assert trace["changes"][-1]["player"]["observation_ids"] == ["100"]
    assert trace["tracks"][0]["verdict"] == "selected"
    with pytest.raises(ValueError, match="native PTS"):
        explain(new, "p", 101, capture=run)
    with pytest.raises(FileExistsError):
        replay(run, new)


@pytest.mark.parametrize("case", ["absent", "changed", "renamed"])
def test_replay_checks_the_registered_overview_before_writing(tmp_path, monkeypatch, case):
    import cv2
    from src.vod_enrichment import trajectory_reconstruction

    monkeypatch.setattr(trajectory_reconstruction, "__file__", str(tmp_path / "src/pkg/reconstruction.py"))
    overview = tmp_path / "web/public/minimaps/m.png"
    overview.parent.mkdir(parents=True)
    ok, png = cv2.imencode(".png", np.full((32, 32, 4), 255, np.uint8))
    assert ok
    overview.write_bytes(png.tobytes())
    run = _round(tmp_path, monkeypatch, overview=overview)
    out, archive = tmp_path / "replay", tmp_path / "observations.zip"
    if case == "renamed":
        overview.rename(overview.with_name("renamed.png"))
        assert replay(run, out)["identical"]
        return
    if case == "absent":
        overview.rename(overview.with_suffix(".unavailable"))
    else:
        overview.write_bytes(b"different overview")
    with pytest.raises(ValueError, match="Registered minimap artwork"):
        replay(run, out, capture_observations=archive)
    assert not out.exists() and not archive.exists()


@pytest.mark.parametrize("item", ["context", "observations", "video", "routes"])
def test_corruption_refused(tmp_path, monkeypatch, item):
    run = _round(tmp_path, monkeypatch)
    if item == "context":
        (run / "evidence/context.json").write_bytes(b"{}")
    elif item == "observations":
        (run / "evidence/initial.json.gz").write_bytes(gzip.compress(b"{}"))
    elif item == "video":
        (tmp_path / "stream").write_bytes(b"replacement")
    else:
        (run / "routes.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        replay(run, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_original_control_and_continuity_capture_share_the_same_frozen_input(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY

    old_root = tmp_path / "old"
    old_root.mkdir()
    original = _round(old_root, monkeypatch, observer_continuity=False)
    default = _round(tmp_path, monkeypatch)
    assert "observer_experiments" not in read(original / "evidence/context.json")
    assert "experiments" not in read(original / "receipt.json")
    assert replay(original, tmp_path / "classic")["identical"]
    assert read(default / "receipt.json")["experiments"] == sorted(OBSERVER_CONTINUITY)
    assert read(default / "evidence/context.json")["observer_experiments"] == sorted(OBSERVER_CONTINUITY)
    assert "compact_life" not in read(default / "receipt.json")
    assert gzip.decompress((original / "evidence/initial.json.gz").read_bytes()) == gzip.decompress(
        (default / "evidence/initial.json.gz").read_bytes()
    )
    # Config and model digests are identical in the two fixture directories.
    replay(original, tmp_path / "upgrade", experiments=["observer-continuity"])
    assert (default / "routes.json").read_bytes() == (tmp_path / "upgrade/routes.json").read_bytes()
    assert replay(default, tmp_path / "explicit", experiments=["observer-continuity"])["identical"]
    assert replay(default, tmp_path / "bare", bare=True)["experiments"] == []
    assert (original / "routes.json").read_bytes() == (tmp_path / "bare/routes.json").read_bytes()


@pytest.mark.parametrize("options", [
    dict(bare=True, experiments=["observer-continuity"]),
    dict(observations="archive"),
    dict(observations_sha256="unbound"),
    dict(capture_observations="new", observations="old", observations_sha256="pin"),
    dict(capture_observations="same", capture_pixels="same"),
])
def test_optional_replay_inputs_require_distinct_targets_and_pins(tmp_path, options):
    with pytest.raises(ValueError):
        replay(tmp_path / "missing", tmp_path / "output", **options)
    assert not (tmp_path / "output").exists()


def test_default_never_uses_a_refined_route_as_its_own_reference(tmp_path, monkeypatch):
    import src.vod_enrichment.trajectory_focus_evidence as focus

    verify = focus.verify_focus
    seen = []

    def check(raw, baseline, source):
        assert "experiments" not in baseline["provenance"]["video_recovery"]
        assert "death_events" in baseline
        assert "visual_relocations" not in raw
        assert source["media_sha256"] == raw["provenance"]["media_sha256"]
        seen.append(True)
        return verify(raw, baseline, source)

    monkeypatch.setattr(focus, "verify_focus", check)
    default = _round(tmp_path, monkeypatch)
    assert replay(default, tmp_path / "control")["identical"]
    assert seen == [True, True, True]


def test_reference_does_not_mutate_native_inputs_or_use_optional_life(monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY

    native = {"observations": ["native"], "compact_life_readings": ["hud"]}
    source = {"map_id": "map"}
    audit = object()

    def solve(raw, *, source, experiments=(), baseline=None, audit=None):
        if not experiments:
            assert "compact_life_readings" not in raw and audit is None
            raw["observations"].append("synthetic")
            source["map_id"] = "other"
            return {"provenance": {}}, ["death"], {"pipeline": "v2"}
        assert experiments == OBSERVER_CONTINUITY
        assert raw == {"observations": ["native"], "compact_life_readings": ["hud"]}
        assert source == {"map_id": "map"}
        assert baseline["death_events"] == ["death"]
        return audit

    monkeypatch.setattr(video, "recover_positions", solve)
    assert video.recover_with_reference(
        native, source=source, experiments=OBSERVER_CONTINUITY, audit=audit,
    ) is audit


def test_default_control_cli_still_fails_on_drift(monkeypatch):
    import sys
    from src.vod_enrichment import trajectory_evidence_replay as cli

    def drift(**kwargs):
        return {"identical": False, "experiments": ["continuity"]}

    monkeypatch.setattr(cli, "replay", drift)
    monkeypatch.setattr(sys, "argv", ["replay", "capture", "output"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_native_center_respects_capture_threshold_and_padding():
    # 200 x 100 crop padded to 640 x 640.
    raw = np.array([[[320, 320, 80], [320, 320, 180], [0]*3, [0]*3, [.1, .2, .8]]])
    batch = dict(input_hw=[640, 640], pre_nms=raw, detector_policy={"conf": .15})
    counts = _before_nms(batch, 0, (100, 50), [10, 20, 200, 100])
    assert counts == dict(within_4px=2, above_threshold=1, best_score=.2)


def test_static_marks_replay_keeps_unaffected_round(tmp_path, monkeypatch):
    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "marks"
    check = replay(run, out, experiments=("static-marks",))
    assert read(out / "routes.json")["frames"] == read(run / "routes.json")["frames"]
    assert check["static_marks"]["sites"] == []
    assert check["static_marks"] == read(out / "receipt.json")["static_marks"]
    assert check["experiments"] == ["static-marks"]


@pytest.mark.parametrize("extras", [
    (),
    ("template-marks", "team-paths", "opening-paths", "prior-paths",
     "symbol-excursions", "short-excursions", "weak-tracks"),
])
def test_replay_decoy_review_alone_or_with_all_paths(tmp_path, monkeypatch, extras):
    run = _round(tmp_path, monkeypatch)
    evidence = run / "evidence/initial.json.gz"
    frozen = evidence.read_bytes()
    original = (run / "routes.json").read_bytes()
    out = tmp_path / "new"
    for name in ("detect", "detect_bundle"):
        monkeypatch.setattr(video, name, lambda *a, **kw: pytest.fail("unexpected inference"))
    check = replay(run, out, experiments=("decoy-votes", *extras))
    assert check == read(out / "comparison.json")
    assert check["experiments"] == sorted(("decoy-votes", *extras))
    receipt = read(out / "receipt.json")
    assert receipt["decoy_reviews"] == check["decoy_reviews"] == []
    assert receipt["disputed_death_locations"] == check["disputed_death_locations"] == 0
    assert ("static_marks" in check) == bool(extras)
    assert read(out / "routes.json")["frames"] == read(run / "routes.json")["frames"]
    assert evidence.read_bytes() == frozen
    assert (run / "routes.json").read_bytes() == original


def test_observer_recovery_receipt_lists_the_exact_experiments(tmp_path, monkeypatch):
    run = _round(tmp_path, monkeypatch)
    expected = sorted((
        "template-marks", "weak-tracks", "team-paths", "symbol-excursions", "opening-paths",
        "short-excursions", "prior-paths", "decoy-votes", "last-slot-portraits", "mirror-slots",
        "transient-marks", "transient-opening", "badge-paths",
    ))
    preset = tmp_path / "preset"
    explicit = tmp_path / "explicit"
    check = replay(run, preset, experiments=["observer-recovery"])
    assert check == replay(run, explicit, experiments=expected)
    assert check["experiments"] == read(preset / "receipt.json")["experiments"] == expected
    assert (preset / "routes.json").read_bytes() == (explicit / "routes.json").read_bytes()
    with pytest.raises(ValueError, match="alone"):
        replay(run, tmp_path / "mixed", experiments=["observer-recovery", "regions"])


def test_observer_recovery_rejects_single_team_minimaps():
    from src.vod_enrichment.trajectory_observer_paths import expand_experiments

    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-recovery"], {"p"})


def test_continuity_is_a_separate_full_observer_preset(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        OBSERVER_RECOVERY, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "continuity"
    check = replay(run, out, experiments=["observer-continuity"])
    assert check["experiments"] == sorted(OBSERVER_RECOVERY | {"continuity"})
    assert check["continuity"] == read(out / "receipt.json")["continuity"]
    assert check["continuity"]["applied_cells"] == 0
    assert read(out / "routes.json")["frames"] == read(run / "routes.json")["frames"]
    for flag in ("observer-continuity", "continuity"):
        with pytest.raises(ValueError, match="full observer"):
            expand_experiments([flag], {"p"})
    with pytest.raises(ValueError, match="alone"):
        expand_experiments(["observer-continuity", "observer-recovery"], None)


def test_sustained_is_opt_in_after_continuity(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "sustained" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "sustained"
    check = replay(run, out, experiments=["observer-sustained"])
    assert check["experiments"] == sorted(OBSERVER_CONTINUITY | {"sustained"})
    assert check["sustained"] == read(out / "receipt.json")["sustained"]
    assert check["sustained"]["applied_cells"] == 0
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-sustained"], {"p"})
    with pytest.raises(ValueError, match="requires continuity"):
        expand_experiments(["sustained"], None)


def test_reacquisition_requires_the_full_observer_chain(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "reacquisition" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "reacquisition"
    check = replay(run, out, experiments=["observer-reacquisition"])
    assert check["experiments"] == sorted(OBSERVER_CONTINUITY | {"sustained", "reacquisition"})
    assert check["reacquisition"] == read(out / "receipt.json")["reacquisition"]
    assert check["reacquisition"]["applied_cells"] == 0
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-reacquisition"], {"p"})
    with pytest.raises(ValueError, match="requires sustained"):
        expand_experiments(["continuity", "reacquisition"], None)


def test_overlap_recovery_requires_reacquisition(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import OBSERVER_CONTINUITY, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "overlap-recovery" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "overlap"
    check = replay(run, out, experiments=["observer-overlap-recovery"])
    assert check["experiments"] == sorted(
        OBSERVER_CONTINUITY | {"sustained", "reacquisition", "overlap-recovery"}
    )
    assert check["overlap_recovery"] == read(out / "receipt.json")["overlap_recovery"]
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-overlap-recovery"], {"p"})
    with pytest.raises(ValueError, match="requires reacquisition"):
        expand_experiments(["overlap-recovery"], None)


def test_overlap_chain_requires_prior_overlap_pass(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import PRESETS, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "overlap-chain" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "chain"
    check = replay(run, out, experiments=["observer-overlap-chain"])
    assert check["experiments"] == sorted(PRESETS["observer-overlap-recovery"] | {"overlap-chain"})
    assert check["overlap_chain"] == read(out / "receipt.json")["overlap_chain"]
    assert check["overlap_chain"]["applied_cells"] == 0
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-overlap-chain"], {"p"})
    with pytest.raises(ValueError, match="requires overlap-recovery"):
        expand_experiments(["overlap-chain"], None)


def test_hidden_teammate_is_opt_in_after_overlap_chain(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import PRESETS, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "hidden-teammate" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "hidden"
    result = replay(run, out, experiments=["observer-hidden-teammate"])
    assert result["experiments"] == sorted(PRESETS["observer-overlap-chain"] | {"hidden-teammate"})
    assert result["hidden_teammate"] == read(out / "receipt.json")["hidden_teammate"]
    assert result["hidden_teammate"]["applied_cells"] == 0
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-hidden-teammate"], {"p"})
    with pytest.raises(ValueError, match="requires overlap-chain"):
        expand_experiments(["hidden-teammate"], None)


def test_anchor_recovery_requires_the_hidden_teammate_pass(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import PRESETS, expand_experiments

    run = _round(tmp_path, monkeypatch)
    assert "anchor-recovery" not in read(run / "receipt.json")["experiments"]
    out = tmp_path / "anchors"
    result = replay(run, out, experiments=["observer-anchor-recovery"])
    assert result["experiments"] == sorted(PRESETS["observer-hidden-teammate"] | {"anchor-recovery"})
    assert result["anchor_recovery"] == read(out / "receipt.json")["anchor_recovery"]
    assert result["anchor_recovery"]["applied_cells"] == 0
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-anchor-recovery"], {"p"})
    with pytest.raises(ValueError, match="requires hidden-teammate"):
        expand_experiments(["anchor-recovery"], None)


def test_portrait_stages_require_anchors_and_record_individual_receipts(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import PRESETS, PORTRAIT_STAGES, expand_experiments

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "portraits"
    result = replay(run, out, experiments=["observer-portrait-recovery"])
    assert result["experiments"] == sorted(PRESETS["observer-anchor-recovery"].union(PORTRAIT_STAGES))
    for stage in PORTRAIT_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        field = stage.replace("-", "_")
        assert result[field] == read(out / "receipt.json")[field]
        assert result[field]["applied_cells"] == 0
        with pytest.raises(ValueError, match="requires anchor-recovery"):
            expand_experiments([stage], None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-portrait-recovery"], {"p"})


def test_relink_is_opt_in_and_records_all_stages(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        PRESETS, RELINK_STAGES, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "relink"
    result = replay(run, out, experiments=["observer-relink"])
    assert result["experiments"] == sorted(PRESETS["observer-portrait-recovery"].union(RELINK_STAGES))
    for stage in RELINK_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        assert stage not in PRESETS["observer-portrait-recovery"]
        field = stage.replace("-", "_")
        assert result[field] == read(out / "receipt.json")[field]
        assert result[field]["applied_cells"] == 0
        with pytest.raises(ValueError, match="requires all portrait"):
            expand_experiments([stage], None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-relink"], {"p"})


def test_opening_recovery_is_explicit_and_preserves_relink(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        OPENING_STAGES, PRESETS, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "opening"
    result = replay(run, out, experiments=["observer-opening"])
    assert result["experiments"] == sorted(PRESETS["observer-relink"].union(OPENING_STAGES))
    assert not set(OPENING_STAGES).intersection(PRESETS["observer-relink"])
    for stage in OPENING_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        field = stage.replace("-", "_")
        assert result[field] == read(out / "receipt.json")[field]
        assert result[field] == {"windows": [], "applied_cells": 0}
        with pytest.raises(ValueError, match="requires all relinking"):
            expand_experiments([stage], None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-opening"], {"p"})


def test_crowd_recovery_is_opt_in_and_records_each_decision(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        CROWD_STAGES, PRESETS, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "crowds"
    comparison = replay(run, out, experiments=["observer-crowds"])
    assert comparison["experiments"] == sorted(PRESETS["observer-opening"].union(CROWD_STAGES))
    assert not set(CROWD_STAGES).intersection(PRESETS["observer-opening"])
    for stage in CROWD_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        key = stage.replace("-", "_")
        assert comparison[key] == read(out / "receipt.json")[key]
        assert comparison[key] == {"windows": [], "applied_cells": 0}
        with pytest.raises(ValueError, match="requires all opening"):
            expand_experiments(PRESETS["observer-relink"] | {stage}, None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-crowds"], {"p"})


def test_reacquire_replay_requires_crowd_passes_and_records_each_stage(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        PRESETS, REACQUIRE_STAGES, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "reacquire"
    comparison = replay(run, out, experiments=["observer-reacquire"])
    assert comparison["experiments"] == sorted(PRESETS["observer-crowds"].union(REACQUIRE_STAGES))
    assert not set(REACQUIRE_STAGES).intersection(PRESETS["observer-crowds"])
    for stage in REACQUIRE_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        key = stage.replace("-", "_")
        assert comparison[key] == read(out / "receipt.json")[key]
        assert comparison[key] == {"windows": [], "applied_cells": 0}
        with pytest.raises(ValueError, match="require all crowd"):
            expand_experiments(PRESETS["observer-opening"] | {stage}, None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-reacquire"], {"p"})


def test_boundary_checks_only_run_after_reacquisition(tmp_path, monkeypatch):
    from src.vod_enrichment.trajectory_observer_paths import (
        BOUNDARY_STAGES, PRESETS, expand_experiments,
    )

    run = _round(tmp_path, monkeypatch)
    out = tmp_path / "boundaries"
    comparison = replay(run, out, experiments=["observer-boundaries"])
    previous = PRESETS["observer-reacquire"]
    assert comparison["experiments"] == sorted(previous.union(BOUNDARY_STAGES))
    assert not previous.intersection(BOUNDARY_STAGES)
    receipt = read(out / "receipt.json")
    for stage in BOUNDARY_STAGES:
        assert stage not in read(run / "receipt.json")["experiments"]
        key = stage.replace("-", "_")
        assert comparison[key] == receipt[key] == {"windows": [], "applied_cells": 0}
        with pytest.raises(ValueError, match="require all reacquisition"):
            expand_experiments(PRESETS["observer-crowds"] | {stage}, None)
    with pytest.raises(ValueError, match="full observer"):
        expand_experiments(["observer-boundaries"], {"p"})
