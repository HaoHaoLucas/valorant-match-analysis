"""Logit fusion: clip, nested fit on earlier VCT only, bootstrap shape."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.metrics import PROB_CLIP, clip_p
from nn.config import BOOTSTRAP_N, BOOTSTRAP_SEED, COMPLEXITY_NOTE_BRIER, FUSION_C
from nn.fusion import (
    align_tree_and_sequence_oof,
    evaluate_fusion,
    fusion_logit,
    nested_logit_fusion,
    stratified_paired_bootstrap,
)
from nn.holdout import (
    SplitManifestFrozenError,
    append_holdout,
    refuse_rebuild_split_manifest,
    score_holdout_once,
)


def _fusion_frame(n_folds: int = 5, n_series_per_fold: int = 4, n_rows: int = 6) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for fold in range(1, n_folds + 1):
        for s in range(n_series_per_fold):
            sid = fold * 100 + s
            for r in range(n_rows):
                y = int((s + r) % 2)
                p_tree = np.clip(0.2 + 0.5 * y + 0.05 * rng.normal(), 0.02, 0.98)
                p_tcn = np.clip(p_tree + 0.03 * rng.normal() - 0.02 * (fold == 5), 0.02, 0.98)
                rows.append(
                    {
                        "map_id": f"{sid}-m1",
                        "round_num": 1 + r // 3,
                        "t": 30_000 + 1000 * r,
                        "series_id": str(sid),
                        "validation_fold": fold,
                        "tier": "VCT" if s > 0 else "VCL",
                        "y": y,
                        "p_tree": p_tree,
                        "p_tcn": p_tcn,
                    }
                )
    return pd.DataFrame(rows)


def test_fusion_logit_clips():
    p = np.array([0.0, 1.0, 0.5, -1.0, 2.0])
    clipped = clip_p(p)
    assert clipped.min() == pytest.approx(PROB_CLIP)
    assert clipped.max() == pytest.approx(1.0 - PROB_CLIP)
    z = fusion_logit(p)
    assert np.all(np.isfinite(z))
    assert fusion_logit(np.array([PROB_CLIP]))[0] == pytest.approx(np.log(PROB_CLIP / (1 - PROB_CLIP)))


def test_fusion_does_not_fit_on_fold_k_val():
    frame = _fusion_frame()
    result = nested_logit_fusion(frame, frame["p_tree"].to_numpy(), frame["p_tcn"].to_numpy())
    assert result.second_calibrator is False
    assert result.c == FUSION_C
    folds = frame["validation_fold"].to_numpy()
    tier = frame["tier"].to_numpy()
    for trace in result.traces:
        if trace.n_train == 0:
            continue
        trained_folds = set(folds[trace.train_mask].astype(int))
        assert trace.fold not in trained_folds
        assert max(trained_folds) < trace.fold
        assert set(tier[trace.train_mask]) == {"VCT"}
        assert not np.any(trace.train_mask & (folds == trace.fold))
        # fold 1 has no fusion prediction
    fold1 = frame["validation_fold"] == 1
    assert np.all(np.isnan(result.p_fusion[fold1.to_numpy()]))
    fold2 = (frame["validation_fold"] >= 2) & (frame["tier"] == "VCT")
    assert np.any(np.isfinite(result.p_fusion[fold2.to_numpy()]))


def test_fusion_fit_unchanged_if_fold_k_labels_flip():
    frame = _fusion_frame()
    p_tree = frame["p_tree"].to_numpy()
    p_tcn = frame["p_tcn"].to_numpy()
    a = nested_logit_fusion(frame, p_tree, p_tcn)
    flipped = frame.copy()
    flipped.loc[flipped["validation_fold"] == 4, "y"] = 1 - flipped.loc[flipped["validation_fold"] == 4, "y"]
    b = nested_logit_fusion(flipped, p_tree, p_tcn)
    coef_a = next(t.coef for t in a.traces if t.fold == 4 and t.coef is not None)
    coef_b = next(t.coef for t in b.traces if t.fold == 4 and t.coef is not None)
    assert np.allclose(coef_a, coef_b)


def test_bootstrap_shape_seed_and_deploy_rule():
    frame = _fusion_frame()
    nested = nested_logit_fusion(frame, frame["p_tree"], frame["p_tcn"])
    mask = (frame["validation_fold"] >= 2) & (frame["tier"] == "VCT") & np.isfinite(nested.p_fusion)
    sub = frame.loc[mask]
    boot = stratified_paired_bootstrap(
        sub, nested.p_fusion[mask.to_numpy()], sub["p_tree"].to_numpy(), n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED
    )
    assert boot.diffs.shape == (1000,)
    assert boot.seed == 42
    assert boot.n == 1000
    assert boot.ci_low <= boot.mean <= boot.ci_high
    assert boot.deploy_fusion is (boot.ci_high < 0)
    assert boot.complexity_note_brier == COMPLEXITY_NOTE_BRIER
    again = stratified_paired_bootstrap(
        sub, nested.p_fusion[mask.to_numpy()], sub["p_tree"].to_numpy(), n=50, seed=42
    )
    third = stratified_paired_bootstrap(
        sub, nested.p_fusion[mask.to_numpy()], sub["p_tree"].to_numpy(), n=50, seed=42
    )
    assert np.allclose(again.diffs, third.diffs)


def test_evaluate_fusion_reports_tree_only_and_no_second_calibrator():
    frame = _fusion_frame()
    report = evaluate_fusion(frame, frame["p_tree"].to_numpy(), frame["p_tcn"].to_numpy())
    assert report["second_calibrator"] is False
    assert report["main_comparison"]["n"] > 0
    assert report["tree_only_fold_2_5"]["n"] >= report["main_comparison"]["n"]
    assert "ci_95" in report["bootstrap"]
    assert report["complexity_note_brier"] == 0.0005


def test_align_tree_and_sequence_oof_on_keys():
    tree = pd.DataFrame(
        {
            "map_id": ["a-m1", "a-m1", "b-m1"],
            "round_num": [1, 1, 1],
            "t": [1.0, 2.0, 1.0],
            "series_id": ["a", "a", "b"],
            "y": [1, 1, 0],
            "p_tree": [0.4, 0.5, 0.6],
            "validation_fold": [2, 2, 2],
            "tier": ["VCT", "VCT", "VCT"],
        }
    )
    seq = pd.DataFrame(
        {
            "map_id": ["a-m1", "a-m1"],
            "round_num": [1, 1],
            "t": [1.0, 2.0],
            "p_tcn": [0.41, 0.52],
        }
    )
    with pytest.raises(ValueError, match="identity"):
        align_tree_and_sequence_oof(tree, seq)
    seq = tree.drop(columns="p_tree").assign(p_tcn=[0.41, 0.52, 0.63])
    merged = align_tree_and_sequence_oof(tree, seq.iloc[::-1])
    assert merged["p_tcn"].tolist() == [0.41, 0.52, 0.63]
    with pytest.raises(ValueError, match="coverage"):
        align_tree_and_sequence_oof(tree, seq.iloc[:-1])
    with pytest.raises(ValueError, match="fold"):
        align_tree_and_sequence_oof(tree, seq.assign(validation_fold=3))


def test_holdout_append_does_not_rewrite_split_manifest(tmp_path):
    manifest = tmp_path / "split_manifest.json"
    manifest.write_text('{"series":[{"series_id":"1","start_date":"2026-08-31"}]}', encoding="utf-8")
    before = manifest.read_text(encoding="utf-8")
    holdout = tmp_path / "holdout_manifest.jsonl"
    append_holdout(
        [{"series_id": "999", "start_date": "2027-01-01", "tier": "VCT", "role": "holdout"}],
        holdout,
        extra={"model_hash": "abc"},
    )
    assert manifest.read_text(encoding="utf-8") == before
    lines = holdout.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    with pytest.raises(SplitManifestFrozenError):
        refuse_rebuild_split_manifest(manifest)
    frame = pd.DataFrame(
        {
            "series_id": ["999", "1"],
            "map_id": ["999-m1", "1-m1"],
            "round_num": [1, 1],
            "y": [1, 0],
        }
    )
    scored = score_holdout_once(frame, np.array([0.2, 0.8]), holdout_path=holdout, split_manifest_path=manifest)
    assert not scored["fitted"] and not scored["scored"]
    assert not holdout.with_suffix(".predictions.parquet").exists()
    with pytest.raises(ValueError, match="missing frozen"):
        score_holdout_once(frame, [], holdout_path=holdout, split_manifest_path=tmp_path / "missing")
    append_holdout(
        [{"series_id": str(i), "start_date": "2027-01-01", "tier": "VCT", "role": "holdout"}
         for i in range(970, 999)],
        holdout,
    )
    with pytest.raises(ValueError, match="dated action grid"):
        score_holdout_once(frame, np.array([0.2, 0.8]), holdout_path=holdout, split_manifest_path=manifest)
    valid = pd.DataFrame({"series_id": [str(i) for i in range(970, 1000)]})
    valid = valid.assign(
        map_id=valid.series_id+"-m1", round_num=1, tier="VCT", role="holdout", start_date="2027-01-01",
        t=1000, action_ms=0, terminal_t=2000, is_main_eval=True, sample_kind="grid", is_terminal=False, y=1,
    )
    def score(data):
        return score_holdout_once(data, np.full(len(data), .6), holdout_path=holdout, split_manifest_path=manifest)
    for bad in (valid.assign(tier="VCL"), valid.assign(start_date="2026-08-31"),
                valid.assign(role="locked_test"), valid.assign(map_id="1-m1")):
        with pytest.raises(ValueError, match="mismatch"):
            score(bad)
    assert not score(valid.assign(is_terminal=True))["scored"]
    with pytest.raises(ValueError, match="incomplete"):
        score(valid.iloc[1:])
    assert not holdout.with_suffix(".predictions.parquet").exists()
    assert score(pd.concat([valid, valid.assign(sample_kind="event")], ignore_index=True))["n"] == 30
    with pytest.raises(FileExistsError):
        score(valid)
    manifest.write_text('{"series":[{"series_id": "999"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="previously assigned"):
        score_holdout_once(frame, np.array([0.2, 0.8]), holdout_path=holdout, split_manifest_path=manifest)
