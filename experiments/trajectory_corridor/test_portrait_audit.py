"""Regression tests for fixed, full-vocabulary, detected-portrait panels."""

from copy import deepcopy
import json
import math
import sys

import pytest

from . import portrait_audit as audit


MODEL = dict(
    class_order=["viper", "omen", "kayo", "non_player"], checkpoint_sha256="b" * 64,
    identity_policy=dict(score_threshold=.9, margin_threshold=.2, readability_threshold=.8),
)


def record(key="one", agent="omen", probabilities=(.05, .9, .04, .01)):
    common = dict(detection_id=key, pts=35.75, crop_sha256="a" * 64)
    label = dict(**common, series="12", cohort="dev", geometry="dense", identity_weight=1,
                 identity_source="review_agreement", identity_target="12-m1-1", agent=agent,
                 nearest_agent="viper", ignore_reason=None)
    prediction = dict(**common, checkpoint_sha256=MODEL["checkpoint_sha256"],
                      identity_probabilities=dict(zip(MODEL["class_order"], probabilities, strict=True)),
                      readability_probability=.8)
    return label, prediction


def masked():
    ref, pred = record("unreadable")
    ref.update(identity_weight=0, identity_target=None, identity_source=None, ignore_reason="unresolved_read")
    return ref, pred


def evaluate(*pairs):
    return audit.score_portraits([p[0] for p in pairs], [p[1] for p in reversed(pairs)], **MODEL)


def test_native_scores_ignore_nearest_and_keep_background_mass():
    data = [record(), record("other", "KAY/O", (.02, .04, .01, .93))]
    before = deepcopy(data)
    first, second = evaluate(*data)
    assert data == before
    assert first["top1"] and first["passed_gate"]
    assert first["brier"] == pytest.approx(.05 ** 2 + .1 ** 2 + .04 ** 2 + .01 ** 2)
    assert not second["top3"] and not second["passed_gate"]
    assert second["confidence"] == .93
    result = audit.summarize([first, second])
    assert (result["top1"], result["top3"], result["labelled"]) == (1, 1, 2)
    assert result["nll"] == pytest.approx(-math.log(.9 * .01) / 2)
    assert result["ece"] == pytest.approx(.415)
    assert result["gate_accepted"] == 1 and result["gate_errors"] == 0


def test_unknown_identity_is_not_a_negative_even_with_rib_metadata():
    rows = evaluate(masked())
    assert rows[0]["target"] is None and rows[0]["top1"] is None
    group, = audit.grouped_scores(rows)
    assert group["unverified_gate_passes"] == 1 and group["labelled"] == 0
    assert group["gate_errors"] == 0 and group["ece"] is group["brier"] is group["nll"] is None


def test_perfect_confidence_and_zero_target_probability_are_finite():
    row, = evaluate(record(agent="viper", probabilities=(0, 1, 0, 0)))
    result = audit.summarize([row])
    assert result["nll"] == pytest.approx(-math.log(1e-12))
    assert result["reliability"] == [dict(bin_index=9, count=1, accuracy=0, confidence=1)]
    assert result["gate_errors"] == 1


def test_report_tiers_separately():
    ref, pred = record("weak")
    ref.update(identity_source="rib_isolated_weak", geometry="isolated")
    scores = evaluate(record(), (ref, pred), masked())
    assert len(audit.grouped_scores(scores)) == 3
    with pytest.raises(ValueError, match="separately"):
        audit.summarize(scores)


@pytest.mark.parametrize("field,value", [
    ("pts", 35.76), ("pts", math.nan), ("pts", -1), ("crop_sha256", "c" * 64), ("crop_sha256", ""),
    ("batch", "old"), ("k", "other-round"), ("identity_probabilities", None),
    ("checkpoint_sha256", "e" * 64), ("readability_probability", True),
    ("readability_probability", -1), ("readability_probability", math.inf),
    ("identity_probabilities", {"viper": 1}),
])
def test_stale_or_invalid_predictions_are_rejected(field, value):
    label, pred = record()
    pred[field] = value
    with pytest.raises(ValueError):
        evaluate((label, pred))


@pytest.mark.parametrize("bad", (0, .04, None, math.nan, -.001, True))
def test_incomplete_or_invalid_mass_is_rejected(bad):
    ref, pred = record()
    pred["identity_probabilities"]["omen"] = bad
    with pytest.raises(ValueError):
        evaluate((ref, pred))


@pytest.mark.parametrize("updates", [
    dict(identity_source="rib_isolated_weak"), dict(identity_source="nearest"),
    dict(identity_weight=0), dict(identity_weight=True), dict(negative_supervision=True),
    dict(player_uid="other"), dict(agent="unknown"), dict(agent="non_player"),
    dict(ignore_reason="life_boundary"), dict(identity_target=1),
    dict(readability="unreadable"), dict(visibility="no_portrait"),
    dict(readability="unreadable", visibility="no_portrait"),
    dict(identity_source="rib_isolated_weak", geometry="isolated", readability="unreadable"),
    dict(identity_source="rib_isolated_weak", geometry="isolated", nearest_mismatch=True),
])
def test_unverified_sources_or_conflicting_identity_never_score(updates):
    ref, pred = record()
    ref.update(updates)
    with pytest.raises(ValueError):
        evaluate((ref, pred))


def test_occlusion_and_readability_are_separate_from_supervision():
    ref, pred = record()
    ref.update(visibility="severe", readability="readable")
    assert evaluate((ref, pred))[0]["top1"]
    ref, pred = masked()
    ref.update(visibility="no_portrait", readability="unreadable")
    assert evaluate((ref, pred))[0]["top1"] is None


def test_complete_one_to_one_panel_required():
    ref, pred = record()
    for labels, predictions in (([ref], []), ([], [pred]), ([ref, ref], [pred]), ([ref], [pred, pred])):
        with pytest.raises(ValueError):
            audit.score_portraits(labels, predictions, **MODEL)


def test_no_pooling_different_time_alignments():
    first, second = record(), record("two")
    for pair, clock in ((first, "old"), (second, "new")):
        for row in pair:
            row["batch"] = clock
    with pytest.raises(ValueError, match="alignment"):
        evaluate(first, second)


def test_no_roster_conditioned_distribution():
    ref, pred = record(probabilities=(.05, .9, .05, 0))
    pred["identity_probabilities"].pop("non_player")
    with pytest.raises(ValueError, match="non-player"):
        audit.score_portraits([ref], [pred], **dict(MODEL, class_order=MODEL["class_order"][:-1]))


@pytest.mark.parametrize("same", ("series", "pixels"))
def test_no_cross_partition_leaks(same):
    label, pred = record("two")
    label["cohort"] = "fit"
    if same == "series":
        pred["crop_sha256"] = label["crop_sha256"] = "c" * 64
    else:
        label["series"] = "4"
    with pytest.raises(ValueError, match="shared across partitions"):
        evaluate(record(), (label, pred))


def test_cli(tmp_path, monkeypatch, capsys):
    ref, pred = record()
    args = ["portrait_audit"]
    for name, data in (("labels", ref), ("predictions", pred), ("model", MODEL)):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        args.append(str(path))
    monkeypatch.setattr(sys, "argv", args)
    audit.main()
    result, = json.loads(capsys.readouterr().out)
    assert result["labelled"] == result["gate_accepted"] == 1
