from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from lightgbm.calibrate import BetaCalibrator, nested_calibrate
from lightgbm.columns import L1
from lightgbm.map_meta import UNK_ID, _seq_ids, agent_id_map
from lightgbm.sample import service_frame
from lightgbm.splits import (
    DEVELOPMENT,
    HOLDOUT,
    INNER_ES_NO_TAIL_ROUNDS,
    LOCKED_REPORT_ONLY,
    attach_split_manifest,
    calendar_day,
    choose_locked_cutoff,
    chronological_group_folds,
    create_split_manifest,
    development_only,
    infer_tier,
    inner_early_stop_indices,
    manifest_group_folds,
)


def _series_frame(rows: list[dict]) -> pd.DataFrame:
    out = []
    for i, row in enumerate(rows):
        item = {
            "series_id": row["series_id"],
            "start_date": row["start_date"],
            "tier": row.get("tier", "VCT"),
            "event_name": row.get("event_name", "VCT 2026: Americas Stage 1"),
            "circuit": row.get("circuit", "Valorant Champions Tour 2026"),
            "y": row.get("y", i % 2),
            "train_weight": row.get("train_weight", 1.0),
            "planted": row.get("planted", 0),
            "map_id": row.get("map_id", f"m{row['series_id']}"),
            "round_num": row.get("round_num", 1),
        }
        out.append(item)
    return pd.DataFrame(out)


def _daily_series(n_days: int, *, start: str = "2026-01-01", extra_on: dict[str, int] | None = None) -> pd.DataFrame:
    days = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    sid = 1
    extras = extra_on or {}
    for day in days:
        key = str(day.date())
        copies = 1 + int(extras.get(key, 0))
        for _ in range(copies):
            rows.append({"series_id": sid, "start_date": key, "tier": "VCT"})
            sid += 1
    return _series_frame(rows)


def test_infer_tier_without_event_or_tier_defaults_vct():
    frame = pd.DataFrame({"series_id": [1, 2], "start_date": ["2026-01-01", "2026-01-02"]})
    got = infer_tier(frame)
    assert list(got) == ["VCT", "VCT"]


def test_infer_tier_from_challengers_event_name():
    frame = pd.DataFrame(
        {
            "series_id": [1, 2],
            "event_name": ["Challengers 2026: Brazil", "VCT 2026: EMEA Stage 2"],
        }
    )
    assert list(infer_tier(frame)) == ["VCL", "VCT"]


def test_chronological_folds_never_train_on_future_series():
    rows = []
    for i, day in enumerate(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01"]):
        rows.append(
            {
                "series_id": i + 1,
                "start_date": pd.Timestamp(day),
                "y": 1,
                "train_weight": 1.0,
            }
        )
    frame = pd.DataFrame(rows)
    folds = chronological_group_folds(frame, n_folds=3)
    assert len(folds) >= 2
    dates = frame["start_date"].to_numpy()
    for tr, va in folds:
        assert dates[tr].max() <= dates[va].min()


def test_same_calendar_day_shares_role_and_fold(tmp_path):
    extra = {"2026-01-05": 4}
    frame = _daily_series(12, extra_on=extra)
    payload = create_split_manifest(frame, tmp_path / "split_manifest.json")
    by_day: dict[str, set[tuple]] = {}
    for row in payload["series"]:
        by_day.setdefault(row["start_date"], set()).add((row["role"], row["validation_fold"]))
    assert all(len(v) == 1 for v in by_day.values())
    cutoff = payload["cutoff_date"]
    cutoff_rows = [r for r in payload["series"] if r["start_date"] == cutoff]
    assert cutoff_rows
    assert all(r["role"] == LOCKED_REPORT_ONLY for r in cutoff_rows)


def test_cutoff_picks_earliest_closest_to_80_percent(tmp_path):
    frame = _daily_series(12)
    series = frame.drop_duplicates("series_id")
    series = series.assign(day=calendar_day(series["start_date"]))
    cutoff = choose_locked_cutoff(series.assign(day=calendar_day(series["start_date"])))
    payload = create_split_manifest(frame, tmp_path / "split_manifest.json")
    assert payload["cutoff_date"] == cutoff
    n = series["series_id"].nunique()
    n_before = int((series.assign(day=calendar_day(series["start_date"]))["day"] < cutoff).sum())
    target = 0.8 * n
    for day in sorted(calendar_day(series["start_date"]).unique()):
        other = int((calendar_day(series["start_date"]) < day).sum())
        assert abs(n_before - target) <= abs(other - target) + 1e-12
        if abs(other - target) == abs(n_before - target):
            assert cutoff <= day


def test_fold_train_dates_strictly_before_val(tmp_path):
    frame = _daily_series(14)
    attached, _ = attach_split_manifest(frame, tmp_path / "split_manifest.json", holdout_path=tmp_path / "h.jsonl")
    dev = development_only(attached).reset_index(drop=True)
    folds = manifest_group_folds(dev)
    days = calendar_day(dev["start_date"]).to_numpy()
    assert [f for f, *_ in folds] == [1, 2, 3, 4, 5]
    for fold, tr, va in folds:
        assert days[tr].max() < days[va].min()
        assert set(days[va]).isdisjoint(set(days[tr]))
        prefix = dev[dev["validation_fold"].isna()]
        if len(prefix):
            assert calendar_day(prefix["start_date"]).max() < days[va].min() or fold >= 1


def test_remainder_dates_go_to_later_blocks(tmp_path):
    frame = _daily_series(14)
    payload = create_split_manifest(frame, tmp_path / "m.json")
    cutoff = payload["cutoff_date"]
    dev_days = sorted({r["start_date"] for r in payload["series"] if r["role"] == DEVELOPMENT})
    assert all(d < cutoff for d in dev_days)
    n_blocks = 6
    base, rem = divmod(len(dev_days), n_blocks)
    sizes = [base] * n_blocks
    for i in range(rem):
        sizes[n_blocks - 1 - i] += 1
    by_fold: dict[int | None, list[str]] = {}
    for day in dev_days:
        fold = next(r["validation_fold"] for r in payload["series"] if r["start_date"] == day)
        by_fold.setdefault(fold, []).append(day)
    got = [len(by_fold.get(None, []))] + [len(by_fold.get(k, [])) for k in range(1, 6)]
    assert got == sizes


def test_locked_rows_cannot_enter_folds(tmp_path):
    frame = _daily_series(14)
    attached, _ = attach_split_manifest(frame, tmp_path / "m.json", holdout_path=tmp_path / "h.jsonl")
    assert (attached["role"] == LOCKED_REPORT_ONLY).any()
    with pytest.raises(ValueError, match="removed before constructing folds"):
        manifest_group_folds(attached)
    dev = development_only(attached).reset_index(drop=True)
    folds = manifest_group_folds(dev)
    locked_ids = set(attached.loc[attached["role"] == LOCKED_REPORT_ONLY, "series_id"].astype(str))
    for _fold, tr, va in folds:
        used = set(dev.iloc[tr]["series_id"].astype(str)) | set(dev.iloc[va]["series_id"].astype(str))
        assert used.isdisjoint(locked_ids)


def test_new_series_on_existing_date_errors(tmp_path):
    frame = _daily_series(12)
    path = tmp_path / "m.json"
    attach_split_manifest(frame, path, holdout_path=tmp_path / "h.jsonl")
    extra = _series_frame([{"series_id": 999, "start_date": frame["start_date"].iloc[0], "tier": "VCT"}])
    mixed = pd.concat([frame, extra], ignore_index=True)
    with pytest.raises(ValueError, match="already in split_manifest"):
        attach_split_manifest(mixed, path, create=False, holdout_path=tmp_path / "h.jsonl")


def test_new_date_appends_holdout_without_rewriting_manifest(tmp_path):
    frame = _daily_series(12)
    path = tmp_path / "m.json"
    holdout = tmp_path / "h.jsonl"
    _, payload = attach_split_manifest(frame, path, holdout_path=holdout)
    original_ids = {r["series_id"] for r in payload["series"]}
    extra = _series_frame([{"series_id": 999, "start_date": "2027-01-01", "tier": "VCT"}])
    mixed = pd.concat([frame, extra], ignore_index=True)
    attached, again = attach_split_manifest(mixed, path, create=False, holdout_path=holdout)
    assert {r["series_id"] for r in again["series"]} == original_ids
    assert attached.loc[attached["series_id"].astype(str) == "999", "role"].iloc[0] == HOLDOUT
    lines = [json.loads(x) for x in holdout.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert any(str(x["series_id"]) == "999" for x in lines)
    assert "2027-01-01" not in {r["start_date"] for r in again["series"]}


def test_create_false_missing_manifest_raises(tmp_path):
    frame = _daily_series(12)
    with pytest.raises(FileNotFoundError):
        attach_split_manifest(frame, tmp_path / "missing.json", create=False, holdout_path=tmp_path / "h.jsonl")


def test_inner_es_tail_is_last_20_percent_and_isolated_from_val(tmp_path):
    frame = _daily_series(20)
    attached, _ = attach_split_manifest(frame, tmp_path / "m.json", holdout_path=tmp_path / "h.jsonl")
    dev = development_only(attached).reset_index(drop=True)
    folds = manifest_group_folds(dev)
    fold, tr, va = folds[-1]
    prefix, tail, use_es = inner_early_stop_indices(dev, tr)
    assert use_es
    tr_days = set(calendar_day(dev.iloc[tr]["start_date"]))
    va_days = set(calendar_day(dev.iloc[va]["start_date"]))
    tail_days = set(calendar_day(dev.iloc[tail]["start_date"]))
    prefix_days = set(calendar_day(dev.iloc[prefix]["start_date"]))
    assert tail_days.isdisjoint(va_days)
    assert tail_days <= tr_days
    assert prefix_days.isdisjoint(tail_days)
    n_dates = len(tr_days)
    assert len(tail_days) == max(1, int(n_dates * 0.20))


def test_inner_es_single_date_disables_early_stop():
    frame = _series_frame(
        [{"series_id": 1, "start_date": "2026-01-01", "tier": "VCT"}]
        * 3
    )
    rows = np.arange(len(frame))
    prefix, tail, use_es = inner_early_stop_indices(frame, rows)
    assert use_es is False
    assert len(tail) == 0
    assert set(prefix) == set(rows)
    assert INNER_ES_NO_TAIL_ROUNDS == 200


def test_inner_es_vcl_tail_uses_only_vcl_dates():
    rows = []
    for i, day in enumerate(pd.date_range("2026-01-01", periods=10, freq="D")):
        rows.append({"series_id": i + 1, "start_date": str(day.date()), "tier": "VCL" if i < 6 else "VCT"})
    frame = _series_frame(rows)
    train_rows = np.arange(len(frame))
    prefix, tail, use_es = inner_early_stop_indices(frame, train_rows, tier="VCL")
    assert use_es
    assert set(frame.iloc[tail]["tier"]) == {"VCL"}
    assert set(frame.iloc[prefix]["tier"]) == {"VCL"}
    vct_prefix, vct_tail, vct_es = inner_early_stop_indices(frame, train_rows, tier="VCT")
    vct_rows = np.concatenate([vct_prefix, vct_tail]) if vct_es else vct_prefix
    assert set(frame.iloc[vct_rows]["tier"]) == {"VCT"}


def test_nested_calibrate_beta_on_earlier_vct_only():
    rows = []
    rng = np.random.default_rng(0)
    for fold in range(1, 6):
        for i in range(8):
            vct = i < 4
            p = 0.2 + 0.1 * (i % 3)
            y = int(p > 0.25) if vct else int(p < 0.25)
            rows.append(
                {
                    "series_id": fold * 10 + i,
                    "start_date": f"2026-0{fold}-01",
                    "tier": "VCT" if vct else "VCL",
                    "validation_fold": fold,
                    "y": y,
                    "train_weight": 1.0,
                    "planted": 0,
                    "map_id": f"m{fold}-{i}",
                    "round_num": 1,
                    "p": p,
                }
            )
    frame = pd.DataFrame(rows)
    oof = frame["p"].to_numpy(dtype=float)
    result = nested_calibrate(frame, oof)
    assert result["chosen"] == "beta"
    fold1 = frame["validation_fold"] == 1
    assert np.isnan(result["nested_pred"]["beta"][fold1.to_numpy()]).all()
    assert (result["selection_mask"] & fold1.to_numpy()).sum() == 0
    assert (frame.loc[result["selection_mask"], "tier"] == "VCT").all()
    assert (frame.loc[result["selection_mask"], "validation_fold"] >= 2).all()

    fit_fold = 2
    earlier_vct = (frame["validation_fold"] < fit_fold) & (frame["tier"] == "VCT")
    va = frame["validation_fold"] == fit_fold
    cal = BetaCalibrator().fit(oof[earlier_vct.to_numpy()], frame.loc[earlier_vct, "y"].to_numpy(), frame.loc[earlier_vct, "train_weight"].to_numpy())
    expected = cal.predict(oof[va.to_numpy()])
    got = result["nested_pred"]["beta"][va.to_numpy()]
    np.testing.assert_allclose(got, expected)

    all_earlier = frame["validation_fold"] < fit_fold
    cal_all = BetaCalibrator().fit(oof[all_earlier.to_numpy()], frame.loc[all_earlier, "y"].to_numpy(), frame.loc[all_earlier, "train_weight"].to_numpy())
    mixed = cal_all.predict(oof[va.to_numpy()])
    assert not np.allclose(mixed, expected)


def test_unseen_agent_maps_to_unk():
    pool = ["jett", "omen"]
    mapping = agent_id_map(pool)
    assert mapping["jett"] == 2
    ids = _seq_ids("jett,miks,omen", mapping, n=5)
    assert ids[0] == mapping["jett"]
    assert ids[1] == UNK_ID
    assert ids[2] == mapping["omen"]


def test_service_frame_preserves_allowed_columns_for_same_key():
    freeze = 28_500.0
    terminal = freeze + 100_000.0
    rows = []
    for t in (freeze, freeze + 1000, terminal, terminal + 1000):
        row = {
            "map_id": "360-m1",
            "round_num": 1,
            "t": t,
            "is_main_eval": t < terminal,
            "sample_kind": "grid",
            "is_terminal": abs(t - terminal) < 1.0,
            "y": 1,
            "action_ms": t - freeze,
        }
        for col in L1:
            row[col] = float(hash(col) % 17)
        rows.append(row)
    frame = pd.DataFrame(rows)
    served = service_frame(frame)
    assert not (served["t"] > terminal).any()
    assert served["is_terminal"].any()
    key_cols = ["map_id", "round_num", "t"]
    merged = served.merge(frame, on=key_cols, suffixes=("_api", "_pq"))
    for col in L1:
        np.testing.assert_allclose(merged[f"{col}_api"].to_numpy(), merged[f"{col}_pq"].to_numpy())
