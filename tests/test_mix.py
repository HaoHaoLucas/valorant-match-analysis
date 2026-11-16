from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.metrics import choose_mix_winner
from lightgbm.splits import (
    apply_mix,
    development_only,
    manifest_group_folds,
    mix_candidates,
    mix_label,
    resolve_mix,
    training_rows_for_mix,
    attach_split_manifest,
)


def _series_frame(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, row in enumerate(rows):
        out.append(
            {
                "series_id": row["series_id"],
                "start_date": row["start_date"],
                "tier": row.get("tier", "VCT"),
                "event_name": row.get(
                    "event_name",
                    "Challengers 2026: Brazil" if row.get("tier") == "VCL" else "VCT 2026: Americas Stage 1",
                ),
                "circuit": row.get(
                    "circuit",
                    "Valorant Challengers League 2026" if row.get("tier") == "VCL" else "Valorant Champions Tour 2026",
                ),
                "y": row.get("y", i % 2),
                "train_weight": row.get("train_weight", 1.0),
                "planted": row.get("planted", 0),
                "map_id": row.get("map_id", f"m{row['series_id']}"),
                "round_num": row.get("round_num", 1),
            }
        )
    return pd.DataFrame(out)


def _mixed_calendar(n_days: int = 18) -> pd.DataFrame:
    days = pd.date_range("2026-01-01", periods=n_days, freq="D")
    rows = []
    sid = 1
    for i, day in enumerate(days):
        key = str(day.date())
        rows.append({"series_id": sid, "start_date": key, "tier": "VCT", "train_weight": 2.0})
        sid += 1
        rows.append({"series_id": sid, "start_date": key, "tier": "VCL", "train_weight": 2.0})
        sid += 1
    return _series_frame(rows)


def test_resolve_mix_aliases():
    assert resolve_mix("vct_vcl") == ("alpha", 1.0)
    assert resolve_mix("vct") == ("vct", 0.0)
    assert resolve_mix("alpha", 0.0) == ("vct", 0.0)
    assert resolve_mix("alpha", 0.25) == ("alpha", 0.25)
    assert mix_label("vct_vcl") == "alpha_1.0"
    assert mix_label("alpha", 1.0) == "alpha_1.0"
    with pytest.raises(ValueError, match="requires vcl_alpha"):
        resolve_mix("alpha")


def test_alpha_scales_vcl_weights_only():
    frame = _mixed_calendar(4)
    original = frame["train_weight"].to_numpy(copy=True)
    out = apply_mix(frame, "alpha", 0.25)
    vct = out["tier"] == "VCT"
    vcl = out["tier"] == "VCL"
    np.testing.assert_allclose(out.loc[vct, "train_weight"], original[vct.to_numpy()])
    np.testing.assert_allclose(out.loc[vcl, "train_weight"], original[vcl.to_numpy()] * 0.25)
    np.testing.assert_allclose(frame["train_weight"], original)
    again = apply_mix(out, "alpha", 0.25)
    np.testing.assert_allclose(again["train_weight"], out["train_weight"])


def test_vct_mix_leaves_weights_and_drops_vcl_train_rows():
    frame = _mixed_calendar(4)
    out = apply_mix(frame, "vct", 0.0)
    np.testing.assert_allclose(out["train_weight"], frame["train_weight"])
    rows = np.arange(len(out))
    fit = training_rows_for_mix(out, rows, "vct", 0.0)
    assert set(out.iloc[fit]["tier"]) == {"VCT"}
    kept = training_rows_for_mix(out, rows, "alpha", 0.5)
    assert len(kept) == len(rows)


def test_val_series_independent_of_mix(tmp_path):
    frame = _mixed_calendar(18)
    attached, _ = attach_split_manifest(frame, tmp_path / "m.json", holdout_path=tmp_path / "h.jsonl")
    dev = development_only(attached).reset_index(drop=True)
    base_folds = manifest_group_folds(dev)
    base_val = {fold: set(dev.iloc[va]["series_id"].astype(str)) for fold, _tr, va in base_folds}
    base_val_vct = {
        fold: set(dev.iloc[va].loc[dev.iloc[va]["tier"] == "VCT", "series_id"].astype(str))
        for fold, _tr, va in base_folds
    }
    assert any(len(s) for s in base_val_vct.values())

    for cand in mix_candidates():
        work = apply_mix(dev, cand["mix"], cand["vcl_alpha"])
        folds = manifest_group_folds(work)
        assert [f for f, *_ in folds] == [f for f, *_ in base_folds]
        for (fold, tr, va), (_f2, tr2, va2) in zip(base_folds, folds):
            assert set(work.iloc[va2]["series_id"].astype(str)) == base_val[fold]
            assert set(work.iloc[va2].loc[work.iloc[va2]["tier"] == "VCT", "series_id"].astype(str)) == base_val_vct[fold]
            fit = training_rows_for_mix(work, tr2, cand["mix"], cand["vcl_alpha"])
            if cand["name"] == "vct":
                assert set(work.iloc[fit]["tier"]) == {"VCT"}
                assert len(fit) < len(tr)
            else:
                np.testing.assert_array_equal(fit, tr2)


def test_choose_mix_prefers_simpler_when_ci_contains_0():
    briers = {"vct": 0.161, "alpha_0.25": 0.160, "alpha_1.0": 0.159}
    vs_best = {
        "vct": {"ci_contains_0": True},
        "alpha_0.25": {"ci_contains_0": True},
        "alpha_1.0": {"ci_contains_0": True},
    }
    chosen, point_best, equivalent = choose_mix_winner(briers, vs_best)
    assert point_best == "alpha_1.0"
    assert chosen == "vct"
    assert "vct" in equivalent


def test_choose_mix_keeps_best_when_simpler_is_outside_ci():
    briers = {"vct": 0.20, "alpha_0.25": 0.16}
    vs_best = {
        "vct": {"ci_contains_0": False},
        "alpha_0.25": {"ci_contains_0": True},
    }
    chosen, point_best, _eq = choose_mix_winner(briers, vs_best)
    assert point_best == "alpha_0.25"
    assert chosen == "alpha_0.25"
